"""E26: per-token-position curves of r²>0.9.

For each (model, layer), plot r²>0.9 fraction as a function of token
position P=0, 1, 2, ..., 50. Reveals:
- Whether the rotation is concentrated at the very first tokens
  (attention-sink-like)
- How fast the recovery happens
- Whether it's position-invariant (Mamba) or position-dependent (attn)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from e15_full_norm_curves import (
    load_model, find_norms, layer_index_from_name, classify_norm_position,
)


DEVICE = torch.device("cpu")
CALIBRATION_TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 12,
    "Call me Ishmael. Some years ago, never mind how long precisely. " * 10,
    "It was the best of times, it was the worst of times. " * 10,
    "All happy families are alike; each unhappy family is unhappy in its own way. " * 8,
    "Mr and Mrs Dursley, of number four, Privet Drive, were proud to say that they were perfectly normal. " * 6,
    "In a hole in the ground there lived a hobbit. Not a nasty dirty wet hole, filled with the ends of worms. " * 6,
]


@torch.no_grad()
def capture_with_positions(model, tok, norms, max_pos=60):
    """For each norm: capture (X, Y, pos) where pos is the position-in-sequence."""
    captured = {name: {"in": [], "out": [], "pos": []} for name, _, _ in norms}

    def make_hook(nm):
        def hook(m, inputs, output):
            if isinstance(inputs, tuple):
                if len(inputs) == 0:
                    return
                x_in = inputs[0]
            else:
                x_in = inputs
            if not torch.is_tensor(x_in):
                return
            x_in = x_in.detach()
            if isinstance(output, tuple):
                output = output[0]
            if not torch.is_tensor(output):
                return
            out = output.detach()
            if x_in.dim() == 3:
                B, T, H = x_in.shape
                pos = torch.arange(T).repeat(B)
                x_in = x_in.reshape(-1, H)
                out = out.reshape(-1, H)
            elif x_in.dim() == 2:
                pos = torch.arange(x_in.shape[0])
            else:
                return
            captured[nm]["in"].append(x_in)
            captured[nm]["out"].append(out)
            captured[nm]["pos"].append(pos)
        return hook

    handles = []
    for name, mod, _ in norms:
        handles.append(mod.register_forward_hook(make_hook(name)))
    try:
        for text in CALIBRATION_TEXTS:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=200).input_ids.to(DEVICE)
            model(ids)
    finally:
        for h in handles:
            h.remove()

    out = {}
    for name in captured:
        if captured[name]["in"]:
            X = torch.cat(captured[name]["in"], dim=0)
            Y = torch.cat(captured[name]["out"], dim=0)
            P = torch.cat(captured[name]["pos"], dim=0)
            out[name] = (X, Y, P)
    return out


def per_position_r2(X, Y, P, max_pos=60):
    """For each position p, compute r²>0.9 fraction restricted to tokens at position p."""
    fracs = {}
    for p in range(max_pos):
        mask = P == p
        if mask.sum().item() < 4:
            continue
        Xs = X[mask]
        Ys = Y[mask]
        # Per-channel r² across the (small) sample of N tokens at this position
        xc = Xs - Xs.mean(0, keepdim=True)
        yc = Ys - Ys.mean(0, keepdim=True)
        num = (xc * yc).sum(0)
        den = (xc.pow(2).sum(0).sqrt() * yc.pow(2).sum(0).sqrt() + 1e-12)
        r = num / den
        r2 = r ** 2
        # Mask NaN (constant-channel cases)
        r2 = torch.where(torch.isfinite(r2), r2, torch.zeros_like(r2))
        fracs[p] = float((r2 > 0.9).float().mean().item())
    return fracs


def compute_model(model_name: str):
    print(f"\n=== {model_name} ===", flush=True)
    try:
        model, tok = load_model(model_name)
    except Exception as e:
        print(f"  FAILED: {e}")
        return None
    norms = find_norms(model)
    t0 = time.time()
    io = capture_with_positions(model, tok, norms, max_pos=60)
    rows = []
    for name, mod, cls in norms:
        if name not in io:
            continue
        X, Y, P = io[name]
        if X.shape != Y.shape or X.shape[1] < 4:
            continue
        per_pos = per_position_r2(X, Y, P, max_pos=60)
        rows.append(dict(
            module=name,
            layer=layer_index_from_name(name),
            position=classify_norm_position(name),
            H=X.shape[1],
            per_pos=per_pos,
        ))
    print(f"  scanned {len(rows)} norms in {time.time()-t0:.1f}s", flush=True)
    del model
    return dict(model=model_name, rows=rows)


def main():
    out_json = ROOT.parent / "results" / "e26_position_curve.json"
    out_json.parent.mkdir(exist_ok=True)

    MODELS = [
        "gpt2",
        "EleutherAI/pythia-160m",
        "EleutherAI/pythia-410m",
        "facebook/opt-125m",
        "HuggingFaceTB/SmolLM-135M",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "state-spaces/mamba-130m-hf",
        "RWKV/rwkv-4-169m-pile",
    ]
    all_results = []
    for m in MODELS:
        try:
            r = compute_model(m)
        except Exception as e:
            print(f"  crashed: {e}", flush=True)
            continue
        if r is None:
            continue
        all_results.append(r)
    with open(out_json, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nresults: {out_json}")


if __name__ == "__main__":
    main()
