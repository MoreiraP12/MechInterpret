"""E22: project the trough-layer's rotated subspace onto vocab.

At the trough layer of select models, compute SVD of the residual stream.
Take the top-K right-singular-vectors (the dominant directions in the
rotated subspace). Multiply by the unembedding matrix (lm_head.weight)
to get a vocab distribution per direction. Report the top-N tokens for
each direction.

This converts the abstract "rotated subspace" into interpretable tokens.

For each model, also compare to:
  (a) the top-K embedding directions: SVD of embedding matrix.
      Tokens at the trough should differ from these (or align with
      function-word-like clusters).
  (b) "axis-aligned" reference: project the K standard basis vectors
      with highest variance onto vocab. This is the "no-rotation"
      baseline.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from e15_full_norm_curves import (
    load_model, find_norms, capture_all_norms,
    layer_index_from_name, classify_norm_position,
)
import e15_full_norm_curves as e15mod
from e3_layernorm_dyt import per_channel_univariate_R2


DEVICE = torch.device("cpu")
PROSE = [
    "The quick brown fox jumps over the lazy dog. " * 6,
    "Call me Ishmael. Some years ago, never mind how long precisely. " * 4,
    "It was the best of times, it was the worst of times. " * 4,
    "All happy families are alike; each unhappy family is unhappy in its own way. " * 4,
    "Mr and Mrs Dursley, of number four, Privet Drive. " * 3,
    "In a hole in the ground there lived a hobbit. " * 4,
]


def find_trough_layer(model, tok):
    """Find the layer with the lowest r²>0.9 fraction among non-embedding norms."""
    norms = find_norms(model)
    e15mod.CALIBRATION_TEXTS = PROSE
    io = e15mod.capture_all_norms(model, tok, norms, token_limit=1500)
    best = (None, None, 1.0)  # name, mod, frac
    for name, mod, cls in norms:
        if name not in io:
            continue
        X, Y = io[name]
        if X.shape != Y.shape or X.shape[1] < 4 or X.shape[0] < 32:
            continue
        r2 = per_channel_univariate_R2(X, Y)
        frac = float((r2 > 0.9).float().mean().item())
        L = layer_index_from_name(name)
        # Skip embedding plateau (L=0,1) and final norm.
        if L < 2:
            continue
        if frac < best[2]:
            best = (name, mod, frac, L)
    return best, io


def top_tokens_for_direction(direction, lm_head_weight, tok, k: int = 15) -> List[str]:
    """direction: (H,) tensor; lm_head_weight: (vocab, H) tensor.
    Return top-k tokens with the largest signed projection.
    """
    scores = lm_head_weight @ direction
    top_vals, top_idx = torch.topk(scores, k=k)
    bot_vals, bot_idx = torch.topk(-scores, k=k)
    def safe_decode(i):
        try:
            return tok.decode([i])
        except Exception:
            return f"<id={i}>"
    top_toks = [safe_decode(int(i)) for i in top_idx.tolist()]
    bot_toks = [safe_decode(int(i)) for i in bot_idx.tolist()]
    return top_toks, bot_toks


@torch.no_grad()
def analyze_model(model_name: str):
    print(f"\n=== {model_name} ===", flush=True)
    try:
        model, tok = load_model(model_name)
    except Exception as e:
        print(f"  FAILED: {e}")
        return None
    best, io = find_trough_layer(model, tok)
    name, mod, frac, L = best
    if name is None:
        print(f"  no trough found")
        return None
    if frac > 0.85:
        print(f"  no real trough (min r²>0.9 = {frac*100:.1f}% > 85%) — skipping")
        return None
    print(f"  trough: {name} (L={L}, r²>0.9 = {frac*100:.1f}%)", flush=True)

    # Use the INPUT to the trough norm (the residual stream at that depth).
    X, _ = io[name]
    print(f"  X shape: {tuple(X.shape)}", flush=True)
    # Center, and use float64 for stable SVD
    Xc = (X - X.mean(dim=0, keepdim=True)).to(torch.float64)
    # SVD — wrap in try/except to avoid crashes
    try:
        U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    except Exception as e:
        print(f"  SVD failed: {e}")
        return None
    S = S.to(torch.float32)
    Vh = Vh.to(torch.float32)
    print(f"  top-10 singular values: {S[:10].tolist()}", flush=True)

    # Find lm_head — either model.lm_head or tied embedding
    lm = None
    if hasattr(model, "lm_head") and hasattr(model.lm_head, "weight"):
        lm = model.lm_head.weight.detach()
    elif hasattr(model, "embed_out") and hasattr(model.embed_out, "weight"):
        lm = model.embed_out.weight.detach()
    elif hasattr(model, "transformer") and hasattr(model.transformer, "wte"):
        lm = model.transformer.wte.weight.detach()  # tied
    elif hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "embed_in"):
        lm = model.gpt_neox.embed_in.weight.detach()
    elif hasattr(model, "model") and hasattr(model.model, "embed_tokens"):
        lm = model.model.embed_tokens.weight.detach()
    elif hasattr(model, "backbone") and hasattr(model.backbone, "embeddings"):
        lm = model.backbone.embeddings.weight.detach()
    elif hasattr(model, "rwkv") and hasattr(model.rwkv, "embeddings"):
        lm = model.rwkv.embeddings.weight.detach()
    else:
        print(f"  could not find lm_head/embedding")
        return None
    print(f"  lm_head shape: {tuple(lm.shape)}", flush=True)
    # Vh is (min(N,H), H). Top K rows are the top K right-singular-vectors.
    K = 8
    results = []
    for k in range(K):
        try:
            v = Vh[k]  # (H,)
            var_frac = float((S[k] ** 2 / (S ** 2).sum()).item())
            top_toks, bot_toks = top_tokens_for_direction(v, lm, tok, k=12)
            results.append(dict(
                rank=k,
                var_frac=var_frac,
                top_tokens=top_toks,
                bot_tokens=bot_toks,
            ))
            print(f"  v_{k} (var={var_frac*100:.1f}%): "
                  f"top: {' | '.join(repr(t) for t in top_toks[:8])}", flush=True)
            print(f"           bottom: {' | '.join(repr(t) for t in bot_toks[:8])}", flush=True)
        except Exception as e:
            print(f"  v_{k} failed: {e}", flush=True)
            continue

    del model
    return dict(
        model=model_name,
        trough_layer=L,
        trough_module=name,
        trough_frac_r2_0_9=frac,
        top_singular_values=S[:20].tolist(),
        directions=results,
    )


def main():
    out_json = ROOT.parent / "results" / "e22_vocab_projection.json"
    out_json.parent.mkdir(exist_ok=True)

    MODELS = [
        "gpt2",
        "EleutherAI/pythia-160m",
        "facebook/opt-125m",
        "HuggingFaceTB/SmolLM-135M",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "state-spaces/mamba-130m-hf",
        "RWKV/rwkv-4-169m-pile",
    ]

    all_results = []
    for m in MODELS:
        try:
            r = analyze_model(m)
        except Exception as e:
            print(f"  {m}: crashed ({e})", flush=True)
            continue
        if r is None:
            continue
        all_results.append(r)

    with open(out_json, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nresults: {out_json}")


if __name__ == "__main__":
    main()
