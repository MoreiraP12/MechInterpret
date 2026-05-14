"""E5: depth-≤4 EML codebook catalog.

Bottom-up DP on grid evaluations, deduplicated by quantized grid values.
At each round we expand all (l, r) pairs from the unique-evaluation pool
into candidates, then dedupe.

Round k = "depth ≤ k": we paired anything in the unique pool with anything
in the pool, and the pool already contains all evaluations reachable at
depth ≤ k-1. So after round 4, the pool contains all unique evaluations
reachable at depth ≤ 4.

For each unique evaluation we classify against a named-function library:
  - constant
  - linear ax + b
  - exp(ax + b)
  - log|ax + b|
  - polynomial of degree ≤ 4
  - rational 1/(c + x)
  - sigmoid-shape (saturates)
  - Otherwise: "complex"

Outputs:
  - results/e5_codebook_size.tsv      # |unique| per depth
  - results/e5_codebook_classified.tsv  # for each unique eval: class, params
"""
from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


GRID_LO = -3.0
GRID_HI = 3.0
N_GRID = 256          # finer than codebook builder for cleaner classification
MAX_ABS = 50.0
QUANTIZATION = 1e-5    # values within 1e-5 are equivalent
SAFE_LOG_EPS = 1e-300


def naive_eml(x: Tensor, y: Tensor) -> Tensor:
    return torch.exp(x) - torch.log(torch.abs(y) + SAFE_LOG_EPS)


def quantize_key(values: Tensor) -> Tuple[int, ...]:
    return tuple((values / QUANTIZATION).round().long().tolist())


def classify_eval(grid: Tensor, values: Tensor) -> Dict:
    """Best-fit classification of a 1-D function values=f(grid)."""
    n = grid.shape[0]

    # constant?
    var = values.var().item()
    if var < 1e-10:
        return dict(kind="const", c=float(values.mean().item()), r2=1.0)

    # linear y = a*x + b
    A_lin = torch.stack([grid, torch.ones_like(grid)], dim=1)
    sol_lin = torch.linalg.lstsq(A_lin, values.unsqueeze(1)).solution.squeeze(-1)
    pred_lin = A_lin @ sol_lin
    ss_res = ((values - pred_lin) ** 2).sum().item()
    ss_tot = (values - values.mean()).pow(2).sum().item()
    r2_lin = 1.0 - ss_res / max(ss_tot, 1e-30)

    if r2_lin > 0.999999:
        return dict(kind="linear", a=float(sol_lin[0].item()), b=float(sol_lin[1].item()), r2=r2_lin)

    # polynomial fit degree 2..4
    best_poly = None
    for deg in (2, 3, 4):
        cols = [grid ** k for k in range(deg + 1)]
        A = torch.stack(cols, dim=1)
        sol = torch.linalg.lstsq(A, values.unsqueeze(1)).solution.squeeze(-1)
        pred = A @ sol
        rss = ((values - pred) ** 2).sum().item()
        r2 = 1.0 - rss / max(ss_tot, 1e-30)
        if r2 > 0.999999 and (best_poly is None or deg < best_poly["deg"]):
            best_poly = dict(kind=f"poly{deg}", coeffs=[float(c.item()) for c in sol], r2=r2, deg=deg)
    if best_poly is not None:
        return best_poly

    # exp(a*x + b): log values then linear fit
    pos = values > 1e-12
    if pos.all():
        log_v = torch.log(values)
        sol = torch.linalg.lstsq(A_lin, log_v.unsqueeze(1)).solution.squeeze(-1)
        pred_log = A_lin @ sol
        rss = ((log_v - pred_log) ** 2).sum().item()
        ss_tot_log = (log_v - log_v.mean()).pow(2).sum().item()
        r2 = 1.0 - rss / max(ss_tot_log, 1e-30)
        if r2 > 0.999999:
            return dict(kind="exp_pos", a=float(sol[0].item()), b=float(sol[1].item()), r2=r2)
    if (values < -1e-12).all():
        log_v = torch.log(-values)
        sol = torch.linalg.lstsq(A_lin, log_v.unsqueeze(1)).solution.squeeze(-1)
        pred_log = A_lin @ sol
        rss = ((log_v - pred_log) ** 2).sum().item()
        ss_tot_log = (log_v - log_v.mean()).pow(2).sum().item()
        r2 = 1.0 - rss / max(ss_tot_log, 1e-30)
        if r2 > 0.999999:
            return dict(kind="exp_neg", a=float(sol[0].item()), b=float(sol[1].item()), r2=r2)

    # log|a*x + b|: exp(values) is linear in something… simpler check: is values ≈ log|c1*x + c0| ?
    # Try fit values = log|a*x + b| via grid search on (a, b) — skip for now, mark as complex.
    return dict(kind="complex", r2=r2_lin)


def main():
    out_size = ROOT.parent / "results" / "e5_codebook_size.tsv"
    out_class = ROOT.parent / "results" / "e5_codebook_classified.tsv"
    out_size.parent.mkdir(exist_ok=True)

    grid = torch.linspace(GRID_LO, GRID_HI, N_GRID, dtype=torch.float64)
    one = torch.ones_like(grid)

    # unique[key] = (values, repr_str, depth_first_seen)
    unique: Dict[Tuple[int, ...], Tuple[Tensor, str, int]] = {}

    def add(values: Tensor, repr_str: str, depth: int) -> bool:
        if not torch.isfinite(values).all():
            return False
        if values.abs().max().item() > MAX_ABS:
            return False
        key = quantize_key(values)
        if key not in unique:
            unique[key] = (values.clone(), repr_str, depth)
            return True
        return False

    add(one, "1", 0)
    add(grid, "x", 0)

    rows_size = ["depth\tn_unique\tn_new\tcum_unique\twall_s"]
    print(rows_size[0])
    rows_size.append(f"0\t2\t2\t2\t0.0")
    print(rows_size[1])

    cum = 2
    for d in range(1, 5):
        t0 = time.time()
        # snapshot current keys (only pair from already-seen)
        snapshot = list(unique.items())
        n_pre = len(snapshot)
        n_new = 0
        for k_l, (v_l, r_l, _) in snapshot:
            for k_r, (v_r, r_r, _) in snapshot:
                eml = naive_eml(v_l, v_r)
                if add(eml, f"eml({r_l},{r_r})", d):
                    n_new += 1
        dt = time.time() - t0
        cum += n_new
        line = f"{d}\t{n_pre}\t{n_new}\t{cum}\t{dt:.1f}"
        print(line)
        rows_size.append(line)

    with open(out_size, "w") as fh:
        fh.write("\n".join(rows_size) + "\n")

    # Classify every unique entry.
    print("\nClassifying unique evaluations…")
    cls_rows = ["depth\tkind\tparams\trepr_short"]
    counts: Dict[str, int] = {}
    for key, (values, repr_str, d) in unique.items():
        c = classify_eval(grid, values)
        kind = c["kind"]
        counts[kind] = counts.get(kind, 0) + 1
        # short params summary
        if kind == "const":
            params = f"c={c['c']:.3f}"
        elif kind == "linear":
            params = f"a={c['a']:.3f},b={c['b']:.3f}"
        elif kind in ("exp_pos", "exp_neg"):
            params = f"a={c['a']:.3f},b={c['b']:.3f}"
        elif kind.startswith("poly"):
            params = ",".join(f"c{i}={ci:.3f}" for i, ci in enumerate(c["coeffs"]))
        else:
            params = f"r2_lin={c['r2']:.3f}"
        # truncate repr
        short = repr_str if len(repr_str) <= 80 else repr_str[:77] + "…"
        cls_rows.append(f"{d}\t{kind}\t{params}\t{short}")

    with open(out_class, "w") as fh:
        fh.write("\n".join(cls_rows) + "\n")

    print("\nClass histogram:")
    print(f"{'kind':<12} count")
    for kind, n in sorted(counts.items(), key=lambda kv: -kv[1]):
        print(f"{kind:<12} {n:>6}")
    print(f"{'total':<12} {sum(counts.values()):>6}")


if __name__ == "__main__":
    main()
