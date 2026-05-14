"""E28: train matched-architecture tiny GPTs (baseline vs U-aware) on TinyStories.

If the U-shape is a real signature of efficient computation, a model
that bakes in the U-pattern as an architectural prior should match a
standard transformer at fewer parameters.

Architecture:
- 6-layer pre-LN decoder transformer
- hidden_dim=192, n_heads=4, ff_dim=768
- vocab 1000 (BPE on TinyStories)

Baseline: full attention + full MLP at every layer.

U-aware: L0-L1 (embedding) and L4-L5 (readout) have diagonal-constrained
attention output projection AND diagonal MLP. L2-L3 (compute trough)
have full attention + full MLP.

Diagonal-constrained means: instead of a full H×H output projection
(or 4H×H MLP), we have a diagonal H×H matrix (just a vector of H
parameters acting per-channel). This forces per-channel processing
in those layers, mirroring the U-shape's axis-aligned regions.

Param count:
- Baseline: 6 × (3*H*H + H*4H + 4H*H) per block + embedding
- U-aware: 4 × (diagonal blocks ~H per matrix) + 2 × (full block) + embedding
- Difference is large: U-aware is ~33% the params of baseline at same H.
"""
from __future__ import annotations

import json
import sys
import time
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


DEVICE = torch.device("cpu")  # M1 MPS for some ops fails for SVD; use CPU
torch.manual_seed(42)


class DiagonalLinear(nn.Module):
    """Diagonal H->H linear: y[i] = w[i] * x[i] + b[i]."""
    def __init__(self, H: int, bias: bool = True):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(H))
        self.bias = nn.Parameter(torch.zeros(H)) if bias else None

    def forward(self, x):
        y = x * self.weight
        if self.bias is not None:
            y = y + self.bias
        return y


class DiagonalAttention(nn.Module):
    """Pseudo-attention: per-channel time-mixing only, no cross-channel.
    Mathematically: y[t, c] = sum_t' a(t, t') * x[t', c]. The mixing
    weights `a` depend on the query (a function of x[t, c]) but only
    use channel c. This is a per-channel attention — no QKV cross-mixing.
    Equivalent in spirit to a per-channel state-space update.
    """
    def __init__(self, H: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(H))
        self.bias = nn.Parameter(torch.zeros(H))
        # Causal moving-average kernel (learnable, length 8)
        self.kernel = nn.Parameter(torch.zeros(8))

    def forward(self, x):
        # x: (B, T, H)
        B, T, H = x.shape
        # Causal conv per channel
        # Pad left by kernel size - 1
        K = self.kernel.shape[0]
        kw = F.softmax(self.kernel, dim=0)
        x_pad = F.pad(x, (0, 0, K - 1, 0))  # pad time
        # conv: y[t, c] = sum_k kw[k] * x_pad[t + K-1 - k, c] = sum_k kw[k] * x[t - k]
        x_perm = x_pad.permute(0, 2, 1)  # (B, H, T+K-1)
        kw_expanded = kw.flip(0).view(1, 1, K).expand(H, 1, K)
        y_perm = F.conv1d(x_perm.reshape(B * H, 1, -1), kw_expanded[:1])
        # Wait — that's wrong. Need group conv over H channels.
        kernel_per_channel = kw.flip(0).view(1, 1, K).expand(H, 1, K)
        y_perm = F.conv1d(x_perm, kernel_per_channel, groups=H)
        y = y_perm.permute(0, 2, 1)  # (B, T, H)
        return self.scale * y + self.bias


class FullAttention(nn.Module):
    """Standard multi-head causal self-attention."""
    def __init__(self, H: int, n_heads: int = 4):
        super().__init__()
        self.H = H
        self.n_heads = n_heads
        self.qkv = nn.Linear(H, 3 * H)
        self.out = nn.Linear(H, H)

    def forward(self, x):
        B, T, H = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        d = H // self.n_heads
        q = q.view(B, T, self.n_heads, d).transpose(1, 2)  # (B, h, T, d)
        k = k.view(B, T, self.n_heads, d).transpose(1, 2)
        v = v.view(B, T, self.n_heads, d).transpose(1, 2)
        scores = (q @ k.transpose(-2, -1)) / (d ** 0.5)
        # Causal mask
        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        scores = scores.masked_fill(mask, float("-inf"))
        attn = F.softmax(scores, dim=-1)
        y = attn @ v
        y = y.transpose(1, 2).contiguous().view(B, T, H)
        return self.out(y)


class FullMLP(nn.Module):
    def __init__(self, H: int, ff: int):
        super().__init__()
        self.fc1 = nn.Linear(H, ff)
        self.fc2 = nn.Linear(ff, H)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class DiagonalMLP(nn.Module):
    """Per-channel MLP: y[i] = w2[i] * gelu(w1[i] * x[i] + b1[i]) + b2[i]."""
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
    def __init__(self, H: int, n_heads: int, ff: int, axis_aligned: bool = False):
        super().__init__()
        self.ln_1 = nn.LayerNorm(H)
        self.ln_2 = nn.LayerNorm(H)
        if axis_aligned:
            self.attn = DiagonalAttention(H)
            self.mlp = DiagonalMLP(H)
        else:
            self.attn = FullAttention(H, n_heads)
            self.mlp = FullMLP(H, ff)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


class TinyGPT(nn.Module):
    def __init__(self, vocab: int, H: int, n_layers: int, n_heads: int,
                 ff: int, axis_aligned_layers: list[int] = None):
        super().__init__()
        if axis_aligned_layers is None:
            axis_aligned_layers = []
        self.token_emb = nn.Embedding(vocab, H)
        self.pos_emb = nn.Embedding(1024, H)
        self.blocks = nn.ModuleList([
            Block(H, n_heads, ff, axis_aligned=(i in axis_aligned_layers))
            for i in range(n_layers)
        ])
        self.ln_f = nn.LayerNorm(H)
        self.lm_head = nn.Linear(H, vocab, bias=False)
        # Tie weights
        self.lm_head.weight = self.token_emb.weight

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
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def n_params(self):
        return sum(p.numel() for p in self.parameters())


def load_tinystories_tokens(max_tokens=200_000):
    """Load TinyStories from HF and tokenize with a simple char-level tokenizer.
    Returns (token_ids, vocab_size, char_to_id)."""
    print("loading tinystories…", flush=True)
    from datasets import load_dataset
    ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
    chars = []
    n = 0
    for ex in ds:
        text = ex["text"]
        chars.append(text)
        n += len(text)
        if n >= max_tokens:
            break
    text = "\n".join(chars)[:max_tokens]
    # Char-level
    vocab = sorted(set(text))
    char_to_id = {c: i for i, c in enumerate(vocab)}
    id_to_char = {i: c for i, c in enumerate(vocab)}
    ids = torch.tensor([char_to_id[c] for c in text], dtype=torch.long)
    print(f"  loaded {len(ids)} tokens, vocab={len(vocab)}", flush=True)
    return ids, len(vocab), char_to_id


def get_batch(data, batch_size, seq_len):
    ix = torch.randint(0, len(data) - seq_len - 1, (batch_size,))
    x = torch.stack([data[i:i + seq_len] for i in ix])
    y = torch.stack([data[i + 1:i + 1 + seq_len] for i in ix])
    return x, y


def train(model, train_data, val_data, n_steps=3000, batch_size=32, seq_len=128, lr=3e-4):
    model = model.to(DEVICE).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    t0 = time.time()
    for step in range(n_steps):
        x, y = get_batch(train_data, batch_size, seq_len)
        x, y = x.to(DEVICE), y.to(DEVICE)
        optimizer.zero_grad()
        _, loss = model(x, y)
        loss.backward()
        optimizer.step()
        if step % 100 == 0:
            with torch.no_grad():
                xv, yv = get_batch(val_data, batch_size, seq_len)
                xv, yv = xv.to(DEVICE), yv.to(DEVICE)
                _, vloss = model(xv, yv)
                elapsed = time.time() - t0
                eta = (n_steps - step) * elapsed / max(1, step)
                print(f"  step {step}/{n_steps}: train={loss.item():.4f} val={vloss.item():.4f} "
                      f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)", flush=True)
            losses.append((step, loss.item(), vloss.item()))
    # Final eval
    with torch.no_grad():
        val_losses = []
        for _ in range(20):
            xv, yv = get_batch(val_data, batch_size, seq_len)
            xv, yv = xv.to(DEVICE), yv.to(DEVICE)
            _, vloss = model(xv, yv)
            val_losses.append(vloss.item())
        final_val = sum(val_losses) / len(val_losses)
    return losses, final_val


def main():
    out_json = ROOT.parent / "results" / "e28_train_matched.json"
    out_json.parent.mkdir(exist_ok=True)

    ids, vocab_size, _ = load_tinystories_tokens(max_tokens=200_000)
    train_size = int(0.95 * len(ids))
    train_data = ids[:train_size]
    val_data = ids[train_size:]
    print(f"train={len(train_data)} val={len(val_data)} tokens, vocab={vocab_size}", flush=True)

    H = 96
    n_layers = 6
    n_heads = 4
    ff = 256
    n_steps = 2000

    print(f"\n=== Baseline (full at every layer) ===", flush=True)
    baseline = TinyGPT(vocab=vocab_size, H=H, n_layers=n_layers, n_heads=n_heads, ff=ff,
                       axis_aligned_layers=[])
    print(f"  params: {baseline.n_params():,}", flush=True)
    t0 = time.time()
    base_losses, base_val = train(baseline, train_data, val_data, n_steps=n_steps,
                                  batch_size=32, seq_len=128, lr=3e-4)
    print(f"  final val loss: {base_val:.4f} ({time.time()-t0:.0f}s training)", flush=True)

    print(f"\n=== U-aware (axis-aligned at L0, L1, L4, L5; full at L2, L3) ===", flush=True)
    uaware = TinyGPT(vocab=vocab_size, H=H, n_layers=n_layers, n_heads=n_heads, ff=ff,
                     axis_aligned_layers=[0, 1, 4, 5])
    print(f"  params: {uaware.n_params():,}", flush=True)
    t0 = time.time()
    ua_losses, ua_val = train(uaware, train_data, val_data, n_steps=n_steps,
                              batch_size=32, seq_len=128, lr=3e-4)
    print(f"  final val loss: {ua_val:.4f} ({time.time()-t0:.0f}s training)", flush=True)

    # Also try a smaller baseline at U-aware's param count
    print(f"\n=== Smaller baseline (H=68 ≈ U-aware param count) ===", flush=True)
    H_small = 68
    smaller = TinyGPT(vocab=vocab_size, H=H_small, n_layers=n_layers, n_heads=4, ff=192,
                      axis_aligned_layers=[])
    print(f"  params: {smaller.n_params():,}", flush=True)
    t0 = time.time()
    sm_losses, sm_val = train(smaller, train_data, val_data, n_steps=n_steps,
                              batch_size=32, seq_len=128, lr=3e-4)
    print(f"  final val loss: {sm_val:.4f} ({time.time()-t0:.0f}s training)", flush=True)

    result = dict(
        baseline=dict(n_params=baseline.n_params(), final_val_loss=base_val, losses=base_losses),
        uaware=dict(n_params=uaware.n_params(), final_val_loss=ua_val, losses=ua_losses),
        smaller_baseline=dict(n_params=smaller.n_params(), final_val_loss=sm_val, losses=sm_losses),
    )
    print("\n=== SUMMARY ===", flush=True)
    print(f"  Baseline ({baseline.n_params():>7,} params): val_loss = {base_val:.4f}", flush=True)
    print(f"  U-aware  ({uaware.n_params():>7,} params): val_loss = {ua_val:.4f}", flush=True)
    print(f"  Smaller  ({smaller.n_params():>7,} params): val_loss = {sm_val:.4f}", flush=True)
    print(f"  Δ(U-aware - Baseline) = {ua_val - base_val:+.4f}", flush=True)
    print(f"  Δ(Smaller - Baseline) = {sm_val - base_val:+.4f}", flush=True)
    print(f"  Δ(U-aware - Smaller) = {ua_val - sm_val:+.4f}", flush=True)
    if ua_val < sm_val:
        print(f"  ✓ U-aware beats matched-param baseline by {sm_val - ua_val:.4f} — U-pattern is informative", flush=True)
    else:
        print(f"  ✗ U-aware does NOT beat matched-param baseline — U-pattern may not be informative", flush=True)

    with open(out_json, "w") as fh:
        json.dump(result, fh, indent=2)
    print(f"\nresults: {out_json}")


if __name__ == "__main__":
    main()
