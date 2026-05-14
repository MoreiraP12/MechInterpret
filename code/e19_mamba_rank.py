"""E19: rank analysis on Mamba & RWKV — does the low-PR/H result hold for
non-attention models?"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from e16_rank_curves import (
    load_model, find_norms, capture_inputs_of_norms,
    layer_index_from_name, classify_norm_position,
    participation_ratio, top_k_var_frac,
)
from e3_layernorm_dyt import per_channel_univariate_R2


def compute_curve(model_name: str):
    print(f"\n=== {model_name} ===", flush=True)
    try:
        model, tok = load_model(model_name)
    except Exception as e:
        print(f"  FAILED: {e}")
        return None
    norms = find_norms(model)
    print(f"  loaded: {len(norms)} norms", flush=True)
    t0 = time.time()
    io = capture_inputs_of_norms(model, tok, norms, token_limit=1500)
    rows = []
    for name, mod, cls in norms:
        if name not in io:
            continue
        X, Y = io[name]
        if X.shape[1] < 4 or X.shape[0] < 32:
            continue
        H = X.shape[1]
        r2 = per_channel_univariate_R2(X, Y) if X.shape == Y.shape else None
        rows.append(dict(
            module=name,
            module_kind=cls,
            layer=layer_index_from_name(name),
            position=classify_norm_position(name),
            H=H,
            frac_r2_0_9=float((r2 > 0.9).float().mean().item()) if r2 is not None else None,
            participation_ratio_normalized=participation_ratio(X) / H,
            top5_var_frac=top_k_var_frac(X, k=5),
        ))
    print(f"  scanned in {time.time()-t0:.1f}s", flush=True)
    del model
    return dict(model=model_name, rows=rows)


def main():
    out = ROOT.parent / "results" / "e19_mamba_rwkv_rank.json"
    MODELS = [
        "state-spaces/mamba-130m-hf",
        "state-spaces/mamba-370m-hf",
        "RWKV/rwkv-4-169m-pile",
    ]
    all_results = []
    for m in MODELS:
        try:
            r = compute_curve(m)
        except Exception as e:
            print(f"  {m}: crashed ({e})", flush=True)
            continue
        if r is None:
            continue
        all_results.append(r)
    with open(out, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nresults: {out}")


if __name__ == "__main__":
    main()
