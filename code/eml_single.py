"""Single-neuron EML probe — for "is this subcircuit *exactly* elementary".

Architecture:
    y(x) = w · eml(phi_x(a1*x + b1), phi_y(a2*x + b2)) + b

After snapping phi_x, phi_y to codebook entries (depth ≤ D), the
recovered closed form is

    y(x) = w · eml( T_x(a1*x + b1), T_y(a2*x + b2) ) + b

with affine reparameterizations of the input absorbed into a1,b1,a2,b2.
Total effective EML tree depth is 1 + D (e.g. D=3 → depth-4 recovery,
matching the proposal's "depth ≤ 4" goal).

Reports `joint_mse` of the snap as the confidence signal: low joint_mse
means the trained EML path *was* expressing an elementary form, and the
snap precisely identified it.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Tuple, Callable, Optional, List

import torch
from torch import Tensor, nn

from eml_core import (
    BSpline1D,
    SymTree,
    CodebookEntry,
    build_codebook,
    naive_eml,
    from_real,
    to_real,
    logeml,
    LMIN,
    LMAX,
)


def _eval_pair(ex: CodebookEntry, ey: CodebookEntry) -> Optional[Tensor]:
    pred = naive_eml(ex.values, ey.values)
    if not torch.isfinite(pred).all():
        return None
    return pred


class SingleEMLNeuron(nn.Module):
    """y(x) = w * eml(phi_x(a1*x+b1), phi_y(a2*x+b2)) + b.

    Includes the same alpha-blended fallback used by EMLKANNeuron so
    training doesn't stall when the EML path is locally bad.
    """

    def __init__(
        self,
        n_knots: int = 16,
        lo: float = -3.0,
        hi: float = 3.0,
        init_phi_x: Optional[SymTree] = None,
        init_phi_y: Optional[SymTree] = None,
        init_w: float = 1.0,
        init_b: float = 0.0,
        init_a1: float = 1.0,
        init_b1: float = 0.0,
        init_a2: float = 1.0,
        init_b2: float = 0.0,
        no_fallback: bool = False,
    ):
        super().__init__()
        self.lo, self.hi = lo, hi
        self.no_fallback = no_fallback
        self.phi_x = BSpline1D(n_knots=n_knots, lo=lo, hi=hi)
        self.phi_y = BSpline1D(n_knots=n_knots, lo=lo, hi=hi)
        if init_phi_x is None:
            init_phi_x = SymTree(kind="leaf", value="x")
        if init_phi_y is None:
            init_phi_y = SymTree(kind="leaf", value="x")
        with torch.no_grad():
            knot_xs = torch.linspace(lo, hi, n_knots)
            self.phi_x.values.copy_(init_phi_x.eval_1d(knot_xs))
            self.phi_y.values.copy_(init_phi_y.eval_1d(knot_xs))
        self.fb_x = BSpline1D(n_knots=n_knots, lo=lo, hi=hi)
        self.fb_y = BSpline1D(n_knots=n_knots, lo=lo, hi=hi)
        # When no_fallback=True, alpha is pinned to 1.
        self.logit_alpha = nn.Parameter(torch.tensor(8.0 if no_fallback else 0.0))
        self.a1 = nn.Parameter(torch.tensor(init_a1))
        self.b1 = nn.Parameter(torch.tensor(init_b1))
        self.a2 = nn.Parameter(torch.tensor(init_a2))
        self.b2 = nn.Parameter(torch.tensor(init_b2))
        self.w = nn.Parameter(torch.tensor(init_w))
        self.b = nn.Parameter(torch.tensor(init_b))

    @property
    def alpha(self) -> Tensor:
        return torch.sigmoid(self.logit_alpha)

    def forward(self, x: Tensor) -> Tensor:
        # x: (N, 1) or (N,)
        if x.dim() == 2:
            x = x.squeeze(-1)
        u = (self.a1 * x + self.b1).clamp(self.lo, self.hi)
        v = (self.a2 * x + self.b2).clamp(self.lo, self.hi)
        u_eval = self.phi_x(u)
        v_eval = self.phi_y(v)
        sl_u = from_real(u_eval)
        sl_v = from_real(v_eval)
        eml_out = to_real(logeml(sl_u, sl_v))
        if self.no_fallback:
            blended = eml_out
        else:
            fb = self.fb_x(u) + self.fb_y(v)
            a = self.alpha
            blended = a * eml_out + (1.0 - a) * fb
        return self.w * blended + self.b


@dataclass
class SingleSnapResult:
    pretty_x: str
    pretty_y: str
    joint_mse: float    # eml-vs-trained mse
    fit_mse: float      # final crystal-model-vs-target mse
    crystal_pred: Tensor


def fit_and_snap_single(
    x_train: Tensor,
    y_train: Tensor,
    *,
    budget_s: float = 6.0,
    lr: float = 3e-2,
    grad_clip: float = 5.0,
    codebook_depth: int = 2,
    leaves: Tuple[str, ...] = ("1", "x", "-x"),
    seed: int = 42,
    init: Tuple[Optional[SymTree], Optional[SymTree]] = (None, None),
    lo: float = -3.0,
    hi: float = 3.0,
    n_knots: int = 16,
    no_fallback: bool = False,
) -> dict:
    """Train SingleEMLNeuron, snap phi_x and phi_y to codebook entries,
    refit the linear (w, b) post-snap.

    Returns a dict with keys: cont_mse, crys_mse, pretty_x, pretty_y,
    joint_mse, alpha, a1, b1, a2, b2, w, b.
    """
    torch.manual_seed(seed)
    if x_train.dim() == 1:
        x_in = x_train.unsqueeze(-1)
    else:
        x_in = x_train
    x_flat = x_in.squeeze(-1)

    model = SingleEMLNeuron(
        n_knots=n_knots, lo=lo, hi=hi,
        init_phi_x=init[0], init_phi_y=init[1],
        no_fallback=no_fallback,
    )
    # 3-phase schedule like EMLKANStack. With no_fallback, single-phase EML.
    def set_phase(phase: int) -> None:
        if no_fallback:
            model.phi_x.values.requires_grad_(True)
            model.phi_y.values.requires_grad_(True)
            model.fb_x.values.requires_grad_(False)
            model.fb_y.values.requires_grad_(False)
            model.logit_alpha.requires_grad_(False)
            return
        phi_train = phase != 1
        fb_train = phase != 2
        alpha_train = phase == 3
        model.phi_x.values.requires_grad_(phi_train)
        model.phi_y.values.requires_grad_(phi_train)
        model.fb_x.values.requires_grad_(fb_train)
        model.fb_y.values.requires_grad_(fb_train)
        model.logit_alpha.requires_grad_(alpha_train)
        # affine and (w,b) always trainable
        if phase == 1:
            model.logit_alpha.data.fill_(-4.0)
        elif phase == 2:
            model.logit_alpha.data.fill_(1.4)

    t0 = time.time()
    p1 = t0 + budget_s * 0.40
    p2 = t0 + budget_s * 0.80
    t_end = t0 + budget_s

    set_phase(1)
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr
    )
    phase = 1
    best = math.inf
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    step = 0

    while time.time() < t_end:
        now = time.time()
        if phase == 1 and now >= p1:
            phase = 2
            set_phase(2)
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
        elif phase == 2 and now >= p2:
            phase = 3
            set_phase(3)
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
        opt.zero_grad()
        y_hat = model(x_flat)
        loss = nn.functional.mse_loss(y_hat, y_train)
        if torch.isnan(loss) or torch.isinf(loss):
            break
        loss.backward()
        nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], max_norm=grad_clip
        )
        opt.step()
        if loss.item() < best:
            best = loss.item()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        step += 1

    model.load_state_dict(best_state)

    with torch.no_grad():
        cont_pred = model(x_flat)
        cont_mse = float(((cont_pred - y_train) ** 2).mean().item())

    # Snap: build codebook on the spline domain [lo, hi].
    grid, entries = build_codebook(
        depth=codebook_depth, lo=lo, hi=hi, n_samples=128, leaves=leaves,
    )
    with torch.no_grad():
        _, y_phi_x = model.phi_x.sample(n=128)
        _, y_phi_y = model.phi_y.sample(n=128)
        target = naive_eml(y_phi_x, y_phi_y)
    target_finite = torch.isfinite(target).all()

    # For large codebooks (D≥3), shortlist top-K candidates per phi by shape
    # distance, then full pair search on K×K. Expressively still depth-D but
    # ~10^4× faster than the full O(|C|²) pair search.
    if len(entries) > 200:
        K = 30
        scored_x = sorted(
            ((float(((y_phi_x - e.values) ** 2).mean().item()), i) for i, e in enumerate(entries)),
            key=lambda t: t[0],
        )[:K]
        scored_y = sorted(
            ((float(((y_phi_y - e.values) ** 2).mean().item()), i) for i, e in enumerate(entries)),
            key=lambda t: t[0],
        )[:K]
        x_idx_pool = [i for _, i in scored_x]
        y_idx_pool = [j for _, j in scored_y]
    else:
        x_idx_pool = list(range(len(entries)))
        y_idx_pool = list(range(len(entries)))

    best_mse = math.inf
    best_i = best_j = 0
    for i in x_idx_pool:
        ex = entries[i]
        for j in y_idx_pool:
            ey = entries[j]
            pred = _eval_pair(ex, ey)
            if pred is None:
                continue
            mse = float(((pred - target) ** 2).mean().item())
            if mse < best_mse:
                best_mse, best_i, best_j = mse, i, j

    sym_x, sym_y = entries[best_i].tree, entries[best_j].tree
    pretty_x, pretty_y = entries[best_i].pretty, entries[best_j].pretty

    # Build the crystal forward and refit (w, b) via closed-form LSQ.
    def crystal_forward_no_wb(x_in_flat: Tensor) -> Tensor:
        u = (model.a1 * x_in_flat + model.b1).clamp(lo, hi)
        v = (model.a2 * x_in_flat + model.b2).clamp(lo, hi)
        return naive_eml(sym_x.eval_1d(u), sym_y.eval_1d(v))

    with torch.no_grad():
        feat = crystal_forward_no_wb(x_flat)  # (N,)
        if not torch.isfinite(feat).all():
            crys_mse = math.inf
            w_new, b_new = float(model.w.item()), float(model.b.item())
            crystal_pred = torch.full_like(y_train, float("nan"))
        else:
            ones = torch.ones_like(feat)
            A = torch.stack([feat, ones], dim=1)  # (N, 2)
            try:
                sol = torch.linalg.lstsq(A, y_train.unsqueeze(1)).solution.squeeze(-1)
                w_new, b_new = float(sol[0].item()), float(sol[1].item())
            except Exception:
                w_new, b_new = float(model.w.item()), float(model.b.item())
            crystal_pred = w_new * feat + b_new
            crys_mse = float(((crystal_pred - y_train) ** 2).mean().item())

    return dict(
        cont_mse=cont_mse,
        crys_mse=crys_mse,
        joint_mse=best_mse,
        pretty_x=pretty_x,
        pretty_y=pretty_y,
        a1=float(model.a1.item()),
        b1=float(model.b1.item()),
        a2=float(model.a2.item()),
        b2=float(model.b2.item()),
        w=w_new,
        b=b_new,
        alpha=float(model.alpha.item()),
        n_codebook=len(entries),
        steps=step,
        crystal_pred=crystal_pred,
        depth_max=1 + codebook_depth,
    )


def closed_form_str(res: dict) -> str:
    """Build a human-readable closed form: y = w·eml(T_x(a1·x+b1), T_y(a2·x+b2)) + b."""
    a1, b1, a2, b2, w, b = res["a1"], res["b1"], res["a2"], res["b2"], res["w"], res["b"]
    def _aff(a, b):
        if abs(a - 1.0) < 1e-3 and abs(b) < 1e-3:
            return "x"
        if abs(b) < 1e-3:
            return f"{a:+.3f}*x"
        if abs(a - 1.0) < 1e-3:
            return f"x{b:+.3f}"
        return f"({a:+.3f}*x{b:+.3f})"
    def _sub(t: str, expr: str) -> str:
        if expr == "x":
            return t
        # naive replace — codebook trees use literal "x"
        return t.replace("x", f"({expr})")
    inner_x = _sub(res["pretty_x"], _aff(a1, b1))
    inner_y = _sub(res["pretty_y"], _aff(a2, b2))
    return f"{w:+.4g} * eml({inner_x}, {inner_y}) {b:+.4g}"
