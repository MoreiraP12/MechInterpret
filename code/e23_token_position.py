"""E23: token-position dependence of the per-channel univariate signature.

For each layer, partition tokens by their position-in-sequence:
  - first_5 : positions 0..4 of each sequence
  - last_5 : positions -5..-1 of each sequence
  - middle : a random sample of positions 10..-10

Compute r²>0.9 fraction separately for each partition.

Hypothesis: if the rotation is context-driven (accumulated history matters),
the r² curve will be flatter for first-5 tokens (no context) and steeper
for last-5 tokens (full context).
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
from e3_layernorm_dyt import per_channel_univariate_R2


DEVICE = torch.device("cpu")
CALIBRATION_TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 6,
    "Call me Ishmael. Some years ago, never mind how long precisely. " * 4,
    "It was the best of times, it was the worst of times. " * 4,
    "All happy families are alike; each unhappy family is unhappy in its own way. " * 4,
    "Mr and Mrs Dursley, of number four, Privet Drive. " * 3,
    "In a hole in the ground there lived a hobbit. " * 4,
]


@torch.no_grad()
def capture_with_positions(model, tok, norms, token_limit=1500):
    """Capture each norm's I/O, plus the position-in-sequence of each token."""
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
                # positions = torch.arange(T)
                # we'll track relative position per row
                pos = torch.arange(T).repeat(B)
                x_in = x_in.reshape(-1, H)
                out = out.reshape(-1, H)
                captured[nm]["in"].append(x_in)
                captured[nm]["out"].append(out)
                captured[nm]["pos"].append(pos)
            elif x_in.dim() == 2:
                # (T, H) or (B*T, H) — assume single batch, sequence
                captured[nm]["in"].append(x_in)
                captured[nm]["out"].append(out)
                captured[nm]["pos"].append(torch.arange(x_in.shape[0]))
        return hook

    handles = []
    for name, mod, _ in norms:
        handles.append(mod.register_forward_hook(make_hook(name)))
    try:
        n = 0
        for text in CALIBRATION_TEXTS:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(DEVICE)
            model(ids)
            n += ids.shape[-1]
            if n >= token_limit:
                break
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


def r2_for_partition(X, Y, mask):
    """r² for the rows where mask=True."""
    Xs = X[mask]
    Ys = Y[mask]
    if Xs.shape[0] < 16:
        return None
    return per_channel_univariate_R2(Xs, Ys)


def compute_position_dependent(model, tok, norms):
    io = capture_with_positions(model, tok, norms, token_limit=1500)
    rows = []
    for name, mod, cls in norms:
        if name not in io:
            continue
        X, Y, P = io[name]
        if X.shape != Y.shape or X.shape[1] < 4:
            continue
        H = X.shape[1]
        n_tot = X.shape[0]

        # Partitions:
        # first_5: P in {0,1,2,3,4}
        # last_5: per-document last 5 — approximate by P >= (max P)-4 within each doc segment
        # middle: P in 10..(maxP-10)
        # For simplicity: use absolute position thresholds (cumulative across docs)
        # Better: use position within each row's segment. We tracked pos per-token already.
        first_mask = P <= 4
        last_mask = P >= 50
        mid_mask = (P >= 10) & (P <= 40)
        all_mask = torch.ones(n_tot, dtype=torch.bool)

        # Compute r²>0.9 fraction per partition
        result = dict(
            module=name,
            layer=layer_index_from_name(name),
            position=classify_norm_position(name),
            H=H,
            n_tokens=n_tot,
        )
        for label, mask in [("all", all_mask), ("first", first_mask),
                            ("mid", mid_mask), ("last", last_mask)]:
            r2 = r2_for_partition(X, Y, mask)
            if r2 is None:
                result[f"frac_{label}"] = None
                result[f"n_{label}"] = int(mask.sum().item())
                continue
            result[f"frac_{label}"] = float((r2 > 0.9).float().mean().item())
            result[f"n_{label}"] = int(mask.sum().item())
        rows.append(result)
    return rows


def main():
    out_json = ROOT.parent / "results" / "e23_token_position.json"
    out_tsv = ROOT.parent / "results" / "e23_token_position.tsv"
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

    rows_out = ["model\tmodule\tlayer\tposition\tH\tn_first\tfrac_first\tn_mid\tfrac_mid\tn_last\tfrac_last\tfrac_all"]
    all_results = []
    for m in MODELS:
        print(f"\n=== {m} ===", flush=True)
        try:
            model, tok = load_model(m)
        except Exception as e:
            print(f"  FAILED: {e}", flush=True)
            continue
        norms = find_norms(model)
        print(f"  {len(norms)} norms", flush=True)
        t0 = time.time()
        try:
            rows = compute_position_dependent(model, tok, norms)
        except Exception as e:
            print(f"  crashed: {e}", flush=True)
            del model
            continue
        print(f"  scanned in {time.time()-t0:.1f}s", flush=True)
        def fmt(v):
            return "-" if v is None else f"{v:.3f}"
        for r in rows:
            rows_out.append(
                f"{m}\t{r['module']}\t{r['layer']}\t{r['position']}\t{r['H']}\t"
                f"{r.get('n_first', 0)}\t{fmt(r.get('frac_first'))}\t"
                f"{r.get('n_mid', 0)}\t{fmt(r.get('frac_mid'))}\t"
                f"{r.get('n_last', 0)}\t{fmt(r.get('frac_last'))}\t"
                f"{fmt(r.get('frac_all'))}"
            )
            all_results.append(dict(model=m, **r))
        del model

    with open(out_tsv, "w") as fh:
        fh.write("\n".join(rows_out) + "\n")
    with open(out_json, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nresults: {out_tsv}, {out_json}")


if __name__ == "__main__":
    main()
