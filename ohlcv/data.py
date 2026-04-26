"""
Runtime data utilities for the SPY OHLCV dataset.

Pre-tokenized .bin files are produced by `tokenizer.tokenize_split_to_bin`.
At runtime we mmap them and sample contiguous (T+1)-token windows.

evaluate_bpb_ohlcv reuses the same metric machinery as text. We define
token_bytes = 1 for every non-special token (BOS/GAP get 0), so val_bpb
becomes "bits per token" -- still vocab-independent and lower-is-better.
"""

import math
import os

import numpy as np
import torch

from .tokenizer import BOS_TOKEN_ID, GAP_TOKEN_ID, VOCAB_SIZE


def _bin_path(dataset_dir, split):
    return os.path.join(dataset_dir, "data", f"{split}.bin")


def load_token_stream(dataset_dir, split):
    path = _bin_path(dataset_dir, split)
    if not os.path.exists(path):
        raise FileNotFoundError(f"OHLCV {split} tokens not found at {path}. Run prepare.py first.")
    return np.memmap(path, dtype=np.int32, mode="r")


def make_dataloader_ohlcv(tokenizer, B, T, split, device="cuda", dataset_dir=None, seed=1337):
    """Yield (inputs, targets, epoch) tuples. Samples contiguous (T+1)-token
    windows uniformly from the token stream. Epoch increments roughly every
    full pass (n_tokens / (B*T) steps)."""
    assert dataset_dir is not None, "dataset_dir required for OHLCV dataloader"
    stream = load_token_stream(dataset_dir, split)
    n = len(stream)
    if n < T + 2:
        raise RuntimeError(f"OHLCV {split} stream too short: {n} tokens, need >= {T + 2}.")

    rng = np.random.default_rng(seed if split == "train" else seed + 1)
    resolved_device = torch.device(device)
    use_cuda = resolved_device.type == "cuda"

    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda)
    cpu_inputs = cpu_buffer[:B * T].view(B, T)
    cpu_targets = cpu_buffer[B * T:].view(B, T)

    if use_cuda:
        gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=resolved_device)
        inputs = gpu_buffer[:B * T].view(B, T)
        targets = gpu_buffer[B * T:].view(B, T)
    else:
        gpu_buffer = None
        inputs = cpu_inputs
        targets = cpu_targets

    rows_x = np.empty((B, T), dtype=np.int64)
    rows_y = np.empty((B, T), dtype=np.int64)

    tokens_per_step = B * T
    tokens_seen = 0
    epoch = 1

    while True:
        starts = rng.integers(0, n - T - 1, size=B)
        for i, s in enumerate(starts):
            window = stream[s:s + T + 1].astype(np.int64)
            rows_x[i] = window[:-1]
            rows_y[i] = window[1:]

        cpu_inputs.copy_(torch.from_numpy(rows_x))
        cpu_targets.copy_(torch.from_numpy(rows_y))
        if use_cuda:
            gpu_buffer.copy_(cpu_buffer, non_blocking=True)

        tokens_seen += tokens_per_step
        if tokens_seen >= n:
            tokens_seen = 0
            epoch += 1

        yield inputs, targets, epoch


def make_token_bytes(device="cpu"):
    """Bytes-per-token lookup for OHLCV vocab. All non-special tokens count
    as 1 byte (so val_bpb == bits-per-token); BOS/GAP count as 0."""
    t = torch.ones(VOCAB_SIZE, dtype=torch.int32)
    t[BOS_TOKEN_ID] = 0
    t[GAP_TOKEN_ID] = 0
    return t.to(device)


@torch.no_grad()
def evaluate_bpb_ohlcv(model, tokenizer, batch_size, device, dataset_dir, max_seq_len, eval_tokens):
    token_bytes = make_token_bytes(device=device)
    val_loader = make_dataloader_ohlcv(
        tokenizer,
        batch_size,
        max_seq_len,
        split="val",
        device=device,
        dataset_dir=dataset_dir,
    )
    steps = max(1, eval_tokens // (batch_size * max_seq_len))
    total_nats = 0.0
    total_bytes = 0
    for _ in range(steps):
        x, y, _ = next(val_loader)
        loss_flat = model(x, y, reduction="none").view(-1)
        y_flat = y.view(-1)
        nbytes = token_bytes[y_flat]
        mask = nbytes > 0
        total_nats += (loss_flat * mask).sum().item()
        total_bytes += nbytes.sum().item()
    if total_bytes == 0:
        raise RuntimeError("Evaluation produced zero non-special tokens; cannot compute BPB.")
    return total_nats / (math.log(2) * total_bytes)
