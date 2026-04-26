"""
OHLCV tokenizer with per-channel log-return quantile bins.

Vocab layout (n_return_bins=256, n_volume_bins=256):
  0..255      open_ret bins
  256..511    high_ret bins
  512..767    low_ret bins
  768..1023   close_ret bins
  1024..1279  volume bins
  1280        BOS
  1281        GAP   (inserted across session boundaries)
Total vocab = 1282.

Returns are computed as log(price_t / prev_close), using the previous
bar's close as the reference. A bar is treated as starting a new session
when the timestamp gap from the prior bar exceeds GAP_MINUTES.
"""

import os
import pickle

import numpy as np
import pyarrow.parquet as pq

N_RETURN_BINS = 256
N_VOLUME_BINS = 256

OPEN_OFFSET = 0
HIGH_OFFSET = OPEN_OFFSET + N_RETURN_BINS
LOW_OFFSET = HIGH_OFFSET + N_RETURN_BINS
CLOSE_OFFSET = LOW_OFFSET + N_RETURN_BINS
VOLUME_OFFSET = CLOSE_OFFSET + N_RETURN_BINS
BOS_TOKEN_ID = VOLUME_OFFSET + N_VOLUME_BINS
GAP_TOKEN_ID = BOS_TOKEN_ID + 1
VOCAB_SIZE = GAP_TOKEN_ID + 1

GAP_MINUTES = 5

CHANNELS = ("open_ret", "high_ret", "low_ret", "close_ret", "volume")
RETURN_OFFSETS = {
    "open_ret": OPEN_OFFSET,
    "high_ret": HIGH_OFFSET,
    "low_ret": LOW_OFFSET,
    "close_ret": CLOSE_OFFSET,
}


def _load_parquet(path):
    table = pq.read_table(path, columns=["ts", "open", "high", "low", "close", "volume"])
    df = table.to_pandas()
    df["ts"] = df["ts"].astype("datetime64[ns, UTC]")
    df = df.sort_values("ts").reset_index(drop=True)
    return df


def _compute_features(df):
    """Compute per-bar (open_ret, high_ret, low_ret, close_ret, log_volume) and gap mask.

    Returns: feats (N, 5) float64, gap_mask (N,) bool — True where a GAP token
    should be inserted *before* this bar (i.e. the bar starts a new session).
    """
    ts = df["ts"].values.astype("datetime64[ns]")
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)

    prev_c = np.empty_like(c)
    prev_c[0] = c[0]
    prev_c[1:] = c[:-1]

    open_ret = np.log(o / prev_c)
    high_ret = np.log(h / prev_c)
    low_ret = np.log(l / prev_c)
    close_ret = np.log(c / prev_c)
    log_volume = np.log1p(v)

    feats = np.stack([open_ret, high_ret, low_ret, close_ret, log_volume], axis=1)

    dt_min = np.empty(len(ts), dtype=np.float64)
    dt_min[0] = 0.0
    dt_min[1:] = (ts[1:] - ts[:-1]).astype("timedelta64[s]").astype(np.float64) / 60.0
    gap_mask = dt_min > GAP_MINUTES
    gap_mask[0] = True
    return feats, gap_mask


def _fit_bin_edges(values, n_bins):
    """Quantile bin edges for `values`. Returns array of shape (n_bins-1,).
    `np.digitize(x, edges)` then maps to ints in [0, n_bins-1]."""
    qs = np.linspace(0.0, 1.0, n_bins + 1)[1:-1]
    edges = np.quantile(values, qs)
    edges = np.unique(edges)
    return edges


class OHLCVTokenizer:
    def __init__(self, bin_edges, dataset="spy_1m"):
        self.bin_edges = bin_edges
        self.dataset = dataset

    @classmethod
    def from_directory(cls, tokenizer_dir, dataset="spy_1m"):
        with open(os.path.join(tokenizer_dir, "tokenizer.pkl"), "rb") as f:
            return pickle.load(f)

    def get_vocab_size(self):
        return VOCAB_SIZE

    def get_bos_token_id(self):
        return BOS_TOKEN_ID

    def get_gap_token_id(self):
        return GAP_TOKEN_ID

    def encode_bars(self, feats, gap_mask):
        """Encode (N, 5) feature array into a 1-D int32 token stream.
        Inserts a GAP token before each session-starting bar."""
        n = len(feats)
        n_gaps = int(gap_mask.sum())
        out = np.empty(n_gaps + 5 * n, dtype=np.int32)
        pos = 0

        bins = np.empty((n, 5), dtype=np.int32)
        for i, ch in enumerate(CHANNELS):
            edges = self.bin_edges[ch]
            bins[:, i] = np.digitize(feats[:, i], edges).astype(np.int32)

        bins[:, 0] = np.clip(bins[:, 0], 0, N_RETURN_BINS - 1) + OPEN_OFFSET
        bins[:, 1] = np.clip(bins[:, 1], 0, N_RETURN_BINS - 1) + HIGH_OFFSET
        bins[:, 2] = np.clip(bins[:, 2], 0, N_RETURN_BINS - 1) + LOW_OFFSET
        bins[:, 3] = np.clip(bins[:, 3], 0, N_RETURN_BINS - 1) + CLOSE_OFFSET
        bins[:, 4] = np.clip(bins[:, 4], 0, N_VOLUME_BINS - 1) + VOLUME_OFFSET

        for i in range(n):
            if gap_mask[i]:
                out[pos] = GAP_TOKEN_ID
                pos += 1
            out[pos:pos + 5] = bins[i]
            pos += 5

        return out[:pos]


def fit_tokenizer_from_parquet(parquet_path, train_fraction=0.85):
    df = _load_parquet(parquet_path)
    feats, gap_mask = _compute_features(df)

    n_train = int(len(feats) * train_fraction)
    train_feats = feats[:n_train]

    bin_edges = {}
    for i, ch in enumerate(CHANNELS):
        n_bins = N_VOLUME_BINS if ch == "volume" else N_RETURN_BINS
        bin_edges[ch] = _fit_bin_edges(train_feats[:, i], n_bins)

    return OHLCVTokenizer(bin_edges=bin_edges)


def tokenize_split_to_bin(parquet_path, tokenizer, out_train_bin, out_val_bin, train_fraction=0.85):
    """Tokenize the full parquet, then split the resulting token stream by
    bar-time (not by token count) to avoid lookahead. Saves int32 .bin files."""
    df = _load_parquet(parquet_path)
    feats, gap_mask = _compute_features(df)

    n_train_bars = int(len(feats) * train_fraction)

    train_tokens = tokenizer.encode_bars(feats[:n_train_bars], gap_mask[:n_train_bars])
    val_gap = gap_mask[n_train_bars:].copy()
    val_gap[0] = True
    val_tokens = tokenizer.encode_bars(feats[n_train_bars:], val_gap)

    os.makedirs(os.path.dirname(out_train_bin), exist_ok=True)
    train_tokens.astype(np.int32).tofile(out_train_bin)
    val_tokens.astype(np.int32).tofile(out_val_bin)
    return len(train_tokens), len(val_tokens)
