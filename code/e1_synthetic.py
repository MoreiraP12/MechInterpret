"""E1: synthetic 1-D elementary function sanity check.

Tests whether the EML stack from autoresearch_p2 can recover known
elementary functions on clean (x, f(x)) training data. This is the
floor: if EML can't recover tanh from clean data, no LLM probing will.

For each f in a curated set, train a continuous EMLKANStack on
(x, f(x)), snap, refit readout, score on held-out grid. Sweep
codebook depth in {1, 2, 3}.

Output: results/e1_synthetic.tsv (one row per (f, depth) pair).
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eml_core import TrainConfig, fit_and_snap


DEVICE = torch.device("cpu")  # MPS unstable for some ops; keep CPU for now


def make_dataset(name: str, n_train: int = 256, n_test: int = 256, lo: float = -3.0, hi: float = 3.0):
    """Build (x_train, y_train), (x_test, y_test) for a named elementary function."""
    torch.manual_seed(0)
    x_train = torch.linspace(lo, hi, n_train).unsqueeze(-1)
    x_test = torch.linspace(lo + 0.05, hi - 0.05, n_test).unsqueeze(-1)
    fns = {
        "tanh": torch.tanh,
        "sigmoid": torch.sigmoid,
        "gelu": lambda v: torch.nn.functional.gelu(v),
        "softplus": torch.nn.functional.softplus,
        "sin": torch.sin,
        "cos": torch.cos,
        "exp": torch.exp,
        "exp_neg": lambda v: torch.exp(-v),
        "x_sq": lambda v: v * v,
        "x_cube": lambda v: v ** 3,
        "abs": torch.abs,
        "lorentz": lambda v: 1.0 / (1.0 + v * v),
        "gauss": lambda v: torch.exp(-(v * v) / 2.0),
        "log1px2": lambda v: torch.log(1.0 + v * v),
        "linear": lambda v: 2.0 * v + 0.5,
    }
    f = fns[name]
    y_train = f(x_train.squeeze(-1))
    y_test = f(x_test.squeeze(-1))
    return x_train, y_train, x_test, y_test, f


FUNCTIONS = [
    "linear",     # trivial baseline; should be MSE ~ 0
    "tanh", "sigmoid", "gelu", "softplus",
    "sin", "cos",
    "exp", "exp_neg",
    "x_sq", "x_cube", "abs",
    "lorentz", "gauss", "log1px2",
]

DEPTHS = [1, 2]   # depth 3 explodes to ~1k entries; skip for first pass


def run_one(fname: str, depth: int, budget_s: float = 8.0, n_neurons: int = 16):
    x_tr, y_tr, x_te, y_te, _ = make_dataset(fname)
    cfg = TrainConfig(
        n_neurons=n_neurons,
        n_knots=16,
        lo=-3.0,
        hi=3.0,
        lr=3e-2,
        budget_s=budget_s,
        alpha_init=0.0,
        seed=42,
    )
    t0 = time.time()
    out = fit_and_snap(
        x_tr, y_tr,
        cfg,
        codebook_depth=depth,
        codebook_leaves=("1", "x", "-x"),
        n_vars=1,
    )
    dt = time.time() - t0

    cont = out["cont_model"]
    crystal = out["crystal_model"]
    with torch.no_grad():
        cp = cont(x_te)
        kp = crystal(x_te)
        test_cont_mse = float(((cp - y_te) ** 2).mean().item())
        test_crys_mse = float(((kp - y_te) ** 2).mean().item())
    return dict(
        fname=fname,
        depth=depth,
        n_codebook=out["n_codebook"],
        train_cont_mse=out["cont_mse"],
        train_crys_mse=out["crys_mse"],
        test_cont_mse=test_cont_mse,
        test_crys_mse=test_crys_mse,
        snap=out["snap_summary"],
        alphas_summary=f"min={min(out['alphas']):.2f} max={max(out['alphas']):.2f} mean={sum(out['alphas'])/len(out['alphas']):.2f}",
        runtime_s=dt,
    )


def main():
    out_path = ROOT.parent / "results" / "e1_synthetic.tsv"
    log_path = ROOT.parent / "logs" / "e1.log"
    out_path.parent.mkdir(exist_ok=True)
    log_path.parent.mkdir(exist_ok=True)

    rows = []
    header = (
        "fname\tdepth\tn_cb\ttrain_cont_mse\ttrain_crys_mse\t"
        "test_cont_mse\ttest_crys_mse\tcrys_below_0.01\tcrys_below_0.001\t"
        "alphas\truntime_s\tsnap"
    )
    print(header)
    rows.append(header)

    summary_log = []
    for depth in DEPTHS:
        for fname in FUNCTIONS:
            t0 = time.time()
            res = run_one(fname, depth, budget_s=8.0, n_neurons=16)
            below_01 = "1" if res["test_crys_mse"] < 0.01 else "0"
            below_001 = "1" if res["test_crys_mse"] < 0.001 else "0"
            row = (
                f"{res['fname']}\t{res['depth']}\t{res['n_codebook']}\t"
                f"{res['train_cont_mse']:.3e}\t{res['train_crys_mse']:.3e}\t"
                f"{res['test_cont_mse']:.3e}\t{res['test_crys_mse']:.3e}\t"
                f"{below_01}\t{below_001}\t{res['alphas_summary']}\t"
                f"{res['runtime_s']:.1f}\t{res['snap']}"
            )
            print(row)
            rows.append(row)

    with open(out_path, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    print(f"\nresults written to {out_path}")


if __name__ == "__main__":
    main()
