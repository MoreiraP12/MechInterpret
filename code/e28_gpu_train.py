"""E28 on GPU: causal validation of the U-shape via matched-arch training.

Train three GPT-style transformers on TinyStories with GPT-2 BPE tokenizer:

(A) BASELINE — 12 layers × 384 hidden × 6 heads × 1536 ff. Full attention
    + full MLP at every layer. ~30M params (excluding embedding).

(B) U-AWARE — same depth/width but at L0, L1, L10, L11 we replace the
    attention with a per-channel causal convolution (no cross-channel
    mixing) and the MLP with a diagonal MLP. Middle 8 layers (L2-L9)
    keep full attention + full MLP. About half the compute params of
    baseline.

(C) SMALLER-BASELINE — standard architecture scaled down to U-aware's
    param count. Same total params; same lack of structural prior.

The decisive comparison is U-AWARE vs SMALLER-BASELINE at matched
params: if U-aware significantly beats it, the U-shape encodes useful
inductive bias.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(42)


# ----- Building blocks --------------------------------------------------------


class FullAttention(nn.Module):
    def __init__(self, H: int, n_heads: int):
        super().__init__()
        self.H, self.n_heads = H, n_heads
        self.qkv = nn.Linear(H, 3 * H, bias=False)
        self.out = nn.Linear(H, H, bias=False)

    def forward(self, x):
        B, T, H = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        d = H // self.n_heads
        q = q.view(B, T, self.n_heads, d).transpose(1, 2)
        k = k.view(B, T, self.n_heads, d).transpose(1, 2)
        v = v.view(B, T, self.n_heads, d).transpose(1, 2)
        # Use sdpa with causal flag (much faster on GPU)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, H)
        return self.out(y)


class DiagonalCausalConvAttn(nn.Module):
    """Per-channel causal convolution. No cross-channel mixing.
    y[t, c] = sum_{k=0..K-1} w_c[k] * x[t-k, c].
    Linear in T*H (vs T²*H for attention)."""

    def __init__(self, H: int, kernel_size: int = 16):
        super().__init__()
        self.K = kernel_size
        # Per-channel learnable kernel
        self.kernel = nn.Parameter(torch.randn(H, kernel_size) * 0.01)
        # Per-channel scale and bias
        self.scale = nn.Parameter(torch.ones(H))
        self.bias = nn.Parameter(torch.zeros(H))

    def forward(self, x):
        # x: (B, T, H)
        B, T, H = x.shape
        K = self.K
        # Softmax over kernel for stability (causal moving-average-like)
        w = F.softmax(self.kernel, dim=-1)  # (H, K)
        # Group conv per channel
        x_pad = F.pad(x.transpose(1, 2), (K - 1, 0))  # (B, H, T+K-1)
        # depthwise conv: weight shape (H, 1, K)
        kw = w.unsqueeze(1).flip(-1)  # (H, 1, K)
        y = F.conv1d(x_pad, kw, groups=H)  # (B, H, T)
        y = y.transpose(1, 2)  # (B, T, H)
        return self.scale * y + self.bias


class FullMLP(nn.Module):
    def __init__(self, H: int, ff: int):
        super().__init__()
        self.fc1 = nn.Linear(H, ff)
        self.fc2 = nn.Linear(ff, H)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class DiagonalMLP(nn.Module):
    """Per-channel nonlinearity: y[c] = w2[c] * gelu(w1[c] * x[c] + b1[c]) + b2[c]."""

    def __init__(self, H: int):
        super().__init__()
        self.w1 = nn.Parameter(torch.ones(H))
        self.b1 = nn.Parameter(torch.zeros(H))
        self.w2 = nn.Parameter(torch.ones(H))
        self.b2 = nn.Parameter(torch.zeros(H))

    def forward(self, x):
        h = F.gelu(x * self.w1 + self.b1)
        return h * self.w2 + self.b2


class Block(nn.Module):
    def __init__(self, H: int, n_heads: int, ff: int, axis_aligned: bool):
        super().__init__()
        self.ln_1 = nn.LayerNorm(H)
        self.ln_2 = nn.LayerNorm(H)
        if axis_aligned:
            self.attn = DiagonalCausalConvAttn(H, kernel_size=16)
            self.mlp = DiagonalMLP(H)
        else:
            self.attn = FullAttention(H, n_heads)
            self.mlp = FullMLP(H, ff)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab: int, H: int, n_layers: int, n_heads: int, ff: int,
                 max_seq_len: int = 512, axis_aligned_layers: List[int] = None):
        super().__init__()
        if axis_aligned_layers is None:
            axis_aligned_layers = []
        self.token_emb = nn.Embedding(vocab, H)
        self.pos_emb = nn.Embedding(max_seq_len, H)
        self.blocks = nn.ModuleList([
            Block(H, n_heads, ff, axis_aligned=(i in axis_aligned_layers))
            for i in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(H)
        self.lm_head = nn.Linear(H, vocab, bias=False)
        # Tie weights
        self.lm_head.weight = self.token_emb.weight
        # GPT-style init
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.ones_(module.weight)
            torch.nn.init.zeros_(module.bias)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(T, device=idx.device)
        x = self.token_emb(idx) + self.pos_emb(pos)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        if targets is None:
            return logits, None
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1),
            ignore_index=-100,
        )
        return logits, loss

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def n_non_embedding_params(self):
        n = 0
        for name, p in self.named_parameters():
            if "emb" in name or "lm_head" in name:
                continue
            n += p.numel()
        return n


# ----- Data --------------------------------------------------------------------


def load_tokens(n_train_tokens: int, n_val_tokens: int):
    """Load TinyStories, tokenize with GPT-2 BPE, return train/val ids."""
    from transformers import AutoTokenizer
    from datasets import load_dataset

    print("loading TinyStories…", flush=True)
    tok = AutoTokenizer.from_pretrained("gpt2")
    ds_train = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    ds_val = load_dataset("roneneldan/TinyStories", split="validation", streaming=True)

    def gather(ds, n):
        ids = []
        for ex in ds:
            ids.extend(tok.encode(ex["text"]))
            ids.append(tok.eos_token_id)
            if len(ids) >= n:
                break
        return torch.tensor(ids[:n], dtype=torch.long)

    train = gather(ds_train, n_train_tokens)
    val = gather(ds_val, n_val_tokens)
    print(f"  train: {len(train)} tokens, val: {len(val)} tokens, vocab: {len(tok)}", flush=True)
    return train, val, len(tok)


def get_batch(data, batch_size, seq_len, device):
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i:i + seq_len] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + seq_len] for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


# ----- Training loop -----------------------------------------------------------


def train_one(model, train_data, val_data, n_steps, batch_size, seq_len, lr,
              eval_every=200, eval_iters=20):
    model = model.to(DEVICE).train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.1)
    # Cosine LR schedule with linear warmup
    warmup = 200
    def lr_at(step):
        if step < warmup:
            return lr * step / warmup
        progress = (step - warmup) / max(1, n_steps - warmup)
        return lr * 0.5 * (1 + math.cos(math.pi * progress))
    losses_curve = []
    t0 = time.time()
    for step in range(n_steps):
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y = get_batch(train_data, batch_size, seq_len, DEVICE)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step % eval_every == 0 or step == n_steps - 1:
            model.eval()
            with torch.no_grad():
                vs = []
                for _ in range(eval_iters):
                    xv, yv = get_batch(val_data, batch_size, seq_len, DEVICE)
                    with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                        _, vloss = model(xv, yv)
                    vs.append(vloss.item())
                vmean = sum(vs) / len(vs)
            elapsed = time.time() - t0
            tok_per_sec = (step + 1) * batch_size * seq_len / elapsed
            eta = (n_steps - step - 1) * elapsed / max(1, step + 1)
            print(f"  step {step:>5}/{n_steps}: train={loss.item():.4f} val={vmean:.4f} "
                  f"lr={lr_at(step):.5f} {tok_per_sec:.0f} tok/s, ETA {eta:.0f}s", flush=True)
            losses_curve.append((step, loss.item(), vmean))
            model.train()
    # Final eval over more iters
    model.eval()
    with torch.no_grad():
        vs = []
        for _ in range(50):
            xv, yv = get_batch(val_data, batch_size, seq_len, DEVICE)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                _, vloss = model(xv, yv)
            vs.append(vloss.item())
        final_val = sum(vs) / len(vs)
    return losses_curve, final_val


def main():
    out_json = Path("/tmp/e28_gpu_results.json")
    out_log = Path("/tmp/e28_gpu_train.log")

    # Smaller token budget for fast iteration, can scale later
    N_TRAIN_TOKENS = 8_000_000
    N_VAL_TOKENS = 200_000
    SEQ_LEN = 192
    BATCH_SIZE = 32
    N_STEPS = 8_000
    LR = 5e-4

    train_data, val_data, vocab = load_tokens(N_TRAIN_TOKENS, N_VAL_TOKENS)

    configs = [
        # Baseline ~14M non-embedding params
        ("baseline", dict(H=288, n_layers=8, n_heads=6, ff=1152, axis_aligned_layers=[])),
        # U-aware: 4 diagonal blocks (L0, L1, L6, L7) — about half the non-embedding params
        ("uaware",   dict(H=288, n_layers=8, n_heads=6, ff=1152, axis_aligned_layers=[0, 1, 6, 7])),
        # Smaller-baseline matched to U-aware non-embedding count via narrower H
        ("smaller",  dict(H=200, n_layers=8, n_heads=4, ff=800, axis_aligned_layers=[])),
    ]

    results = {}
    for name, cfg in configs:
        print(f"\n=== {name} ===")
        torch.manual_seed(42)
        model = TinyGPT(vocab=vocab, max_seq_len=SEQ_LEN, **cfg)
        print(f"  total params: {model.n_params():,} "
              f"(non-emb: {model.n_non_embedding_params():,})")
        t0 = time.time()
        curve, fv = train_one(model, train_data, val_data,
                              n_steps=N_STEPS,
                              batch_size=BATCH_SIZE,
                              seq_len=SEQ_LEN,
                              lr=LR)
        wall = time.time() - t0
        results[name] = dict(
            cfg=cfg,
            total_params=int(model.n_params()),
            non_emb_params=int(model.n_non_embedding_params()),
            final_val_loss=fv,
            losses=curve,
            wall_s=wall,
        )
        with open(out_json, "w") as f:
            json.dump(results, f, indent=2)
        print(f"  final val loss: {fv:.4f} ({wall:.0f}s training)", flush=True)
        del model
        torch.cuda.empty_cache()

    print("\n=== SUMMARY ===")
    for name, r in results.items():
        print(f"  {name:<10} ({r['total_params']:>10,} params, "
              f"non-emb {r['non_emb_params']:>9,}): val_loss = {r['final_val_loss']:.4f}")
    if "uaware" in results and "smaller" in results:
        delta = results["smaller"]["final_val_loss"] - results["uaware"]["final_val_loss"]
        if delta > 0:
            print(f"\n  ✓ U-aware beats smaller-baseline by {delta:.4f} nats per token "
                  f"at matched params. U-pattern is informative.")
        else:
            print(f"\n  ✗ U-aware does NOT beat smaller-baseline (Δ = {delta:.4f}). "
                  f"U-pattern not informative as constraint.")
    print(f"\nresults: {out_json}")


if __name__ == "__main__":
    main()
