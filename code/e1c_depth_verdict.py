"""E1c: depth-bounded recovery verdict per the proposal.

For each elementary target f, run multi-seed × depth sweep with no_fallback
=True (so the recovered form is purely an EML tree). Compute the verdict:

    "elementary at depth ≤ D" iff some (seed, depth' ≤ D) achieves
    joint_mse < J_THRESH AND test_crys_mse < M_THRESH.

If no (seed, depth) below D achieves the thresholds, we report
"not recoverable at depth ≤ D under this recipe" — the proposal's
moderate-success negative-result regime.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eml_single import fit_and_snap_single
from eml_core import build_codebook, naive_eml
from e1_synthetic import make_dataset


FUNCTIONS = [
    "linear", "tanh", "sigmoid", "gelu", "softplus",
    "sin", "cos", "exp", "exp_neg",
    "x_sq", "x_cube", "abs",
    "lorentz", "gauss", "log1px2",
]
DEPTHS = [1, 2, 3]
SEEDS = [42, 7, 123, 2024]      # 4 seeds (was 5 — drop one for budget)
J_THRESH = 0.01    # snap fidelity threshold (joint_mse low → snap is faithful)
M_THRESH = 0.01    # final test MSE threshold

# Budget per fit. With no_fallback, training is light; depth-3 snap dominates.
BUDGETS = {1: 4.0, 2: 4.0, 3: 5.0}


def _eval_test(r: dict, x_te_flat, y_te, depth: int) -> float:
    _, entries = build_codebook(depth=depth, lo=-3.0, hi=3.0, n_samples=128, leaves=("1", "x", "-x"))
    by_pretty = {e.pretty: e.tree for e in entries}
    if r["pretty_x"] not in by_pretty or r["pretty_y"] not in by_pretty:
        return float("inf")
    sx = by_pretty[r["pretty_x"]]
    sy = by_pretty[r["pretty_y"]]
    with torch.no_grad():
        u = (r["a1"] * x_te_flat + r["b1"]).clamp(-3.0, 3.0)
        v = (r["a2"] * x_te_flat + r["b2"]).clamp(-3.0, 3.0)
        feat = naive_eml(sx.eval_1d(u), sy.eval_1d(v))
        if not torch.isfinite(feat).all():
            return float("inf")
        pred = r["w"] * feat + r["b"]
        return float(((pred - y_te) ** 2).mean().item())


def main():
    out_path = ROOT.parent / "results" / "e1c_depth_verdict.tsv"
    log_path = ROOT.parent / "logs" / "e1c.log"
    out_path.parent.mkdir(exist_ok=True)
    log_path.parent.mkdir(exist_ok=True)

    rows = []
    header = (
        "fname\tdepth\tbest_seed\tcont_mse\tjoint_mse\ttest_crys_mse\t"
        "verdict\truntime_s\tpretty_x\tpretty_y\twb_summary"
    )
    print(header)
    rows.append(header)

    summary = {}
    for fname in FUNCTIONS:
        x_tr, y_tr, x_te, y_te, _ = make_dataset(fname)
        x_tr_flat = x_tr.squeeze(-1)
        x_te_flat = x_te.squeeze(-1)
        per_fn = {}
        for depth in DEPTHS:
            t0 = time.time()
            best = None
            best_seed = None
            for seed in SEEDS:
                r = fit_and_snap_single(
                    x_tr_flat, y_tr,
                    budget_s=BUDGETS[depth],
                    codebook_depth=depth,
                    leaves=("1", "x", "-x"),
                    seed=seed,
                    no_fallback=True,
                )
                if not torch.isfinite(r["crystal_pred"]).all():
                    continue
                if best is None or r["joint_mse"] < best["joint_mse"]:
                    best = r
                    best_seed = seed
            dt = time.time() - t0
            if best is None:
                row = f"{fname}\t{depth}\t-\t-\t-\t-\tFAIL_NO_FINITE\t{dt:.1f}\t-\t-\t-"
                print(row)
                rows.append(row)
                continue
            test_mse = _eval_test(best, x_te_flat, y_te, depth)
            verdict = (
                "RECOVERED"
                if (best["joint_mse"] < J_THRESH and test_mse < M_THRESH)
                else ("approx" if test_mse < M_THRESH else "fail")
            )
            wb = (
                f"a1={best['a1']:.3g} b1={best['b1']:.3g} "
                f"a2={best['a2']:.3g} b2={best['b2']:.3g} "
                f"w={best['w']:.3g} b={best['b']:.3g}"
            )
            row = (
                f"{fname}\t{depth}\t{best_seed}\t{best['cont_mse']:.3e}\t"
                f"{best['joint_mse']:.3e}\t{test_mse:.3e}\t"
                f"{verdict}\t{dt:.1f}\t{best['pretty_x']}\t{best['pretty_y']}\t{wb}"
            )
            print(row)
            rows.append(row)
            per_fn[depth] = dict(joint_mse=best['joint_mse'], test_mse=test_mse, verdict=verdict)
        summary[fname] = per_fn

    with open(out_path, "w") as fh:
        fh.write("\n".join(rows) + "\n")

    summary_path = ROOT.parent / "results" / "e1c_depth_verdict.json"
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\nresults: {out_path}\nsummary: {summary_path}")


if __name__ == "__main__":
    main()
