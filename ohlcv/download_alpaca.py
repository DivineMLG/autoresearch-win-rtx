"""
Download SPY 1-minute bars from Alpaca (free IEX feed) into a single parquet.

Reads APCA_API_KEY_ID and APCA_API_SECRET_KEY from env. Writes to the
autoresearch cache: <CACHE_DIR>/datasets/spy_1m/data/spy_1m.parquet
"""

import argparse
import os
import sys
import time
from datetime import datetime, timezone

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from alpaca.data.historical import StockHistoricalDataClient
from alpaca.data.requests import StockBarsRequest
from alpaca.data.timeframe import TimeFrame
from alpaca.data.enums import Adjustment, DataFeed


def _resolve_cache_dir():
    env_cache = os.environ.get("AUTORESEARCH_CACHE_DIR")
    if env_cache:
        return os.path.expanduser(env_cache)
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return os.path.join(local_app_data, "autoresearch")
    return os.path.join(os.path.expanduser("~"), ".cache", "autoresearch")


def download(symbol="SPY", start="2016-01-01", end=None, out_path=None):
    key_id = os.environ.get("APCA_API_KEY_ID")
    secret = os.environ.get("APCA_API_SECRET_KEY")
    if not key_id or not secret:
        sys.exit("APCA_API_KEY_ID / APCA_API_SECRET_KEY not set in env.")

    if end is None:
        end = datetime.now(timezone.utc).strftime("%Y-%m-%d")

    if out_path is None:
        cache = _resolve_cache_dir()
        out_dir = os.path.join(cache, "datasets", "spy_1m", "data")
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, "spy_1m.parquet")

    client = StockHistoricalDataClient(key_id, secret)
    req = StockBarsRequest(
        symbol_or_symbols=symbol,
        timeframe=TimeFrame.Minute,
        start=datetime.fromisoformat(start).replace(tzinfo=timezone.utc),
        end=datetime.fromisoformat(end).replace(tzinfo=timezone.utc),
        adjustment=Adjustment.SPLIT,
        feed=DataFeed.IEX,
    )

    print(f"Fetching {symbol} 1-min bars from {start} to {end} (IEX feed)...")
    t0 = time.time()
    bars = client.get_stock_bars(req)
    df = bars.df
    if df.empty:
        sys.exit(f"No bars returned for {symbol}. Check date range / API access.")

    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
    df = df.rename(columns={"timestamp": "ts"})
    df = df[["ts", "open", "high", "low", "close", "volume"]].sort_values("ts").reset_index(drop=True)

    table = pa.Table.from_pandas(df, preserve_index=False)
    pq.write_table(table, out_path, compression="snappy")

    dt = time.time() - t0
    print(f"Saved {len(df):,} bars to {out_path} in {dt:.1f}s")
    print(f"  Date range: {df['ts'].iloc[0]}  to  {df['ts'].iloc[-1]}")
    print(f"  Columns: {list(df.columns)}")
    print(f"  Sample: open={df['open'].iloc[0]:.2f}  close={df['close'].iloc[-1]:.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--symbol", default="SPY")
    parser.add_argument("--start", default="2016-01-01")
    parser.add_argument("--end", default=None)
    args = parser.parse_args()
    download(symbol=args.symbol, start=args.start, end=args.end)
