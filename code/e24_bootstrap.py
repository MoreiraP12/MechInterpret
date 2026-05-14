"""E24: bootstrap stability of the per-channel univariate curve.

For each (model, distribution), sample N=10 disjoint prose/code/math snippets
(each ~150 tokens) and compute the curve independently. Report mean ± std
of r²>0.9 fraction per layer.

If std is small (< 5%), the curve is robust. If large, our point estimates
are unreliable.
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
    load_model, find_norms, capture_all_norms,
    layer_index_from_name, classify_norm_position,
)
import e15_full_norm_curves as e15mod
from e3_layernorm_dyt import per_channel_univariate_R2


# 10 short prose paragraphs (each ~150 tokens after BPE).
PROSE_SAMPLES = [
    "The quick brown fox jumps over the lazy dog. The dog awoke and stretched, looking around the misty morning meadow. Birds were already singing in the distance. Somewhere a stream gurgled quietly. " * 2,
    "Call me Ishmael. Some years ago, never mind how long precisely, having little or no money in my purse and nothing in particular to interest me on shore, I thought I would sail about a little. " * 2,
    "It was the best of times, it was the worst of times. The age of wisdom and the age of foolishness, the epoch of belief and the epoch of incredulity. " * 2,
    "All happy families are alike; each unhappy family is unhappy in its own way. The Oblonskys' household was in such a state that the wife had discovered her husband's intrigue. " * 2,
    "Mr and Mrs Dursley were perfectly normal, thank you very much. They were the last people you would expect to be involved in anything strange or mysterious. " * 2,
    "In a hole in the ground there lived a hobbit. Not a nasty dirty wet hole, filled with the ends of worms and an oozy smell, but a comfortable hole. " * 2,
    "She walked along the cliff edge, the cold wind biting at her cheeks. Below her, the waves crashed against the rocks. Far out at sea, a single sail caught the dying light of the setting sun. " * 2,
    "The library smelled of old paper and leather. Sunlight slanted through the high windows, illuminating dust motes dancing in the air. Rows upon rows of books waited patiently for readers. " * 2,
    "In the early hours of the morning the city was almost silent. The streets, usually filled with the noise of traffic and people, were now empty. A lone cyclist passed through an intersection. " * 2,
    "He had been writing for hours, the words flowing from his pen as if of their own accord. The blank pages of his notebook filled steadily, each one capturing a fragment of his mind. " * 2,
]


@torch.no_grad()
def compute_curve_single(model, tok, norms, texts, token_limit=400):
    """Single-sample curve."""
    e15mod.CALIBRATION_TEXTS = texts
    io = e15mod.capture_all_norms(model, tok, norms, token_limit=token_limit)
    rows = {}
    for name, mod, cls in norms:
        if name not in io:
            continue
        X, Y = io[name]
        if X.shape != Y.shape or X.shape[1] < 4 or X.shape[0] < 16:
            continue
        r2 = per_channel_univariate_R2(X, Y)
        rows[name] = float((r2 > 0.9).float().mean().item())
    return rows


def bootstrap_curves(model, tok, norms, n_samples=10):
    """For each prose sample, compute the full curve. Returns
    {module_name: list_of_fracs}."""
    results = {}
    for i in range(n_samples):
        texts = [PROSE_SAMPLES[i]]
        rows = compute_curve_single(model, tok, norms, texts, token_limit=200)
        for name, frac in rows.items():
            results.setdefault(name, []).append(frac)
    return results


def main():
    out_json = ROOT.parent / "results" / "e24_bootstrap.json"
    out_tsv = ROOT.parent / "results" / "e24_bootstrap.tsv"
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

    rows_out = ["model\tmodule\tlayer\tposition\tH\tn_samples\tmean_r²>0.9\tstd_r²>0.9\tmin\tmax"]
    all_results = []
    for m in MODELS:
        print(f"\n=== {m} ===", flush=True)
        try:
            model, tok = load_model(m)
        except Exception as e:
            print(f"  FAILED: {e}", flush=True)
            continue
        norms = find_norms(model)
        print(f"  {len(norms)} norms; running 10 bootstrap samples…", flush=True)
        t0 = time.time()
        boot = bootstrap_curves(model, tok, norms, n_samples=10)
        print(f"  done in {time.time()-t0:.1f}s", flush=True)
        for name, fracs in boot.items():
            if len(fracs) < 5:
                continue
            t = torch.tensor(fracs)
            row = dict(
                model=m,
                module=name,
                layer=layer_index_from_name(name),
                position=classify_norm_position(name),
                n_samples=len(fracs),
                mean=float(t.mean().item()),
                std=float(t.std().item()),
                min=float(t.min().item()),
                max=float(t.max().item()),
                fracs=fracs,
            )
            all_results.append(row)
            H_name = ""
            rows_out.append(
                f"{m}\t{name}\t{row['layer']}\t{row['position']}\tH\t{row['n_samples']}\t"
                f"{row['mean']:.3f}\t{row['std']:.3f}\t{row['min']:.3f}\t{row['max']:.3f}"
            )
        del model

    with open(out_tsv, "w") as fh:
        fh.write("\n".join(rows_out) + "\n")
    with open(out_json, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nresults: {out_tsv}, {out_json}")


if __name__ == "__main__":
    main()
