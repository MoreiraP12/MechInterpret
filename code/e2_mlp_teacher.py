"""E2: tiny-MLP teacher → EML snap (two-tier).

For each elementary target f:
  1. Train tiny MLP (1->32->32->1, GELU) on (x, f(x))
  2. Treat MLP I/O as black-box subcircuit
  3. Tier A: single-neuron snap (proposal's strong-success regime — one
     closed-form tree). Verdict RECOVERED iff joint_mse < 0.01 AND test_crys_mse < 0.01.
  4. Tier B: multi-neuron basis pursuit (N=8 stack with LSQ readout refit).
     Verdict APPROX-RECOVERED iff test_crys_mse < 0.01.

Reports the gap: how often does basis pursuit succeed where single-neuron
fails? This is the "moderate success" regime quantified.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eml_single import fit_and_snap_single
from eml_core import (
    TrainConfig, fit_and_snap, build_codebook, naive_eml,
)
from e1_synthetic import make_dataset


FUNCTIONS = ["tanh", "sigmoid", "gelu", "sin", "cos", "exp_neg", "x_sq", "gauss"]
DEPTHS_SINGLE = [1, 2, 3]
DEPTHS_MULTI = [1, 2]
SEEDS = [42, 7, 123]


class TinyMLP(nn.Module):
    def __init__(self, h: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Linear(h, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def train_mlp(x_tr, y_tr, n_steps: int = 2000, lr: float = 3e-3, h: int = 32, seed: int = 0):
    torch.manual_seed(seed)
    m = TinyMLP(h=h)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for _ in range(n_steps):
        opt.zero_grad()
        y_hat = m(x_tr)
        loss = ((y_hat - y_tr) ** 2).mean()
        loss.backward()
        opt.step()
    return m, float(loss.item())


def eval_single_test(r, x_te_flat, y_te, depth):
    _, entries = build_codebook(depth=depth, lo=-3.0, hi=3.0, n_samples=128, leaves=("1", "x", "-x"))
    by_pretty = {e.pretty: e.tree for e in entries}
    if r["pretty_x"] not in by_pretty or r["pretty_y"] not in by_pretty:
        return float("inf")
    tx = by_pretty[r["pretty_x"]]
    ty = by_pretty[r["pretty_y"]]
    with torch.no_grad():
        u = (r["a1"] * x_te_flat + r["b1"]).clamp(-3.0, 3.0)
        v = (r["a2"] * x_te_flat + r["b2"]).clamp(-3.0, 3.0)
        feat = naive_eml(tx.eval_1d(u), ty.eval_1d(v))
        if not torch.isfinite(feat).all():
            return float("inf")
        pred = r["w"] * feat + r["b"]
        return float(((pred - y_te) ** 2).mean().item())


def main():
    out_path = ROOT.parent / "results" / "e2_mlp_teacher.tsv"
    out_path.parent.mkdir(exist_ok=True)

    rows = []
    header = (
        "fname\tmlp_train_mse\ttierA_best_d\ttierA_joint_mse\ttierA_test_mse\ttierA_form\t"
        "tierB_d\ttierB_test_mse\ttierB_top_form"
    )
    print(header)
    rows.append(header)

    for fname in FUNCTIONS:
        x_tr, y_tr, x_te, y_te, _ = make_dataset(fname)
        x_tr_flat = x_tr.squeeze(-1)
        x_te_flat = x_te.squeeze(-1)

        m, mlp_train_mse = train_mlp(x_tr, y_tr, n_steps=2000, lr=3e-3, seed=0)
        with torch.no_grad():
            mlp_y_tr = m(x_tr).detach()
            mlp_y_te = m(x_te).detach()

        # Tier A: single-neuron, sweep depths × seeds, pick lowest joint_mse.
        best_a = None
        best_a_d = None
        best_a_seed = None
        for depth in DEPTHS_SINGLE:
            for seed in SEEDS:
                r = fit_and_snap_single(
                    x_tr_flat, mlp_y_tr,
                    budget_s=3.0,
                    codebook_depth=depth,
                    leaves=("1", "x", "-x"),
                    seed=seed,
                    no_fallback=True,
                )
                if not torch.isfinite(r["crystal_pred"]).all():
                    continue
                if best_a is None or r["joint_mse"] < best_a["joint_mse"]:
                    best_a = r
                    best_a_d = depth
                    best_a_seed = seed
        if best_a is not None:
            tierA_test = eval_single_test(best_a, x_te_flat, mlp_y_te, best_a_d)
            tierA_form = f"eml({best_a['pretty_x']},{best_a['pretty_y']}) [d={best_a_d}]"
            tierA_jmse = f"{best_a['joint_mse']:.2e}"
            tierA_test_str = f"{tierA_test:.2e}"
        else:
            tierA_test = float("inf")
            tierA_form = "FAIL"
            tierA_jmse = "-"
            tierA_test_str = "-"

        # Tier B: multi-neuron basis pursuit (N=8 stack, depths 1-2)
        best_b = None
        best_b_d = None
        for depth in DEPTHS_MULTI:
            cfg = TrainConfig(n_neurons=8, n_knots=16, budget_s=4.0, alpha_init=0.0)
            res = fit_and_snap(
                x_tr_flat.unsqueeze(-1), mlp_y_tr,
                cfg, codebook_depth=depth, n_vars=1,
            )
            with torch.no_grad():
                pred = res["crystal_model"](x_te_flat.unsqueeze(-1))
                tmse = float(((pred - mlp_y_te) ** 2).mean().item())
            if best_b is None or tmse < best_b["test_mse"]:
                best_b = dict(snap=res["snap_summary"], test_mse=tmse, depth=depth)
                best_b_d = depth

        row = (
            f"{fname}\t{mlp_train_mse:.3e}\t{best_a_d}\t{tierA_jmse}\t{tierA_test_str}\t"
            f"{tierA_form}\t{best_b_d}\t{best_b['test_mse']:.2e}\t{best_b['snap']}"
        )
        print(row)
        rows.append(row)

    with open(out_path, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    print(f"\nresults: {out_path}")


if __name__ == "__main__":
    main()
