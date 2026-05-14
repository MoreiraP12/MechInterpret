"""E17: extended architecture scan — add 5+ more models to E15.

Use the E15 scanning code but with more architectures:
  - Qwen2.5-0.5B (Llama-style RMSNorm, GQA)
  - Phi-1.5 (parallel residual + LN — second parallel example beyond Pythia!)
  - Bloom-560m (sequential ALiBi)
  - SmolLM2-135M (newer SmolLM)
  - OLMo-1B / similar if available
  - StableLM-3B / Cerebras-GPT
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

# Reuse E15 helpers
from e15_full_norm_curves import (
    load_model, find_norms, capture_all_norms,
    layer_index_from_name, classify_norm_position,
)
from e3_layernorm_dyt import per_channel_univariate_R2


def compute_curve(model_name: str):
    print(f"\n=== {model_name} ===", flush=True)
    try:
        model, tok = load_model(model_name)
    except Exception as e:
        print(f"  FAILED to load: {e}")
        return None
    norms = find_norms(model)
    norm_kinds = set(k for _, _, k in norms)
    print(f"  loaded: {len(norms)} norms ({norm_kinds})", flush=True)
    t0 = time.time()
    io = capture_all_norms(model, tok, norms, token_limit=1500)

    rows = []
    for name, mod, cls in norms:
        if name not in io:
            continue
        X, Y = io[name]
        if X.shape != Y.shape or X.shape[1] < 4 or X.shape[0] < 32:
            continue
        H = X.shape[1]
        r2 = per_channel_univariate_R2(X, Y)
        rows.append(dict(
            module=name,
            module_kind=cls,
            layer=layer_index_from_name(name),
            position=classify_norm_position(name),
            H=H,
            n_tokens=int(X.shape[0]),
            frac_r2_0_9=float((r2 > 0.9).float().mean().item()),
            frac_r2_0_5=float((r2 > 0.5).float().mean().item()),
            mean_r2=float(r2.mean().item()),
        ))
    print(f"  scanned in {time.time()-t0:.1f}s", flush=True)
    del model
    return dict(model=model_name, rows=rows)


def main():
    out_tsv = ROOT.parent / "results" / "e17_extended_scan.tsv"
    out_json = ROOT.parent / "results" / "e17_extended_scan.json"
    out_tsv.parent.mkdir(exist_ok=True)

    MODELS = [
        "Qwen/Qwen2.5-0.5B",                       # modern Llama-style RMSNorm
        "microsoft/phi-1_5",                        # parallel residual + LN!
        "bigscience/bloom-560m",                    # ALiBi, sequential LN
        "HuggingFaceTB/SmolLM2-135M",               # newer SmolLM
        "stabilityai/stablelm-3b-4e1t",             # Llama-style 3B
        "allenai/OLMo-1B-hf",                       # OLMo
        "EleutherAI/pythia-1.4b",                   # bigger pythia for final-norm scaling
    ]

    rows = ["model\tmodule\tmodule_kind\tlayer\tposition\tH\tfrac_r²>0.9\tfrac_r²>0.5\tmean_r²"]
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
        for sub in r["rows"]:
            rows.append(
                f"{m}\t{sub['module']}\t{sub['module_kind']}\t{sub['layer']}\t{sub['position']}\t"
                f"{sub['H']}\t{sub['frac_r2_0_9']:.3f}\t{sub['frac_r2_0_5']:.3f}\t{sub['mean_r2']:.3f}"
            )

    with open(out_tsv, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    with open(out_json, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nresults: {out_tsv}, {out_json}")


if __name__ == "__main__":
    main()
