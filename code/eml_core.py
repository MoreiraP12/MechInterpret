"""eml_core — primitives + snap pipeline reused from autoresearch_p2 (apr 2026).

Self-contained: signed-log primitives, LogEML, BSpline1D, EMLKANNeuron,
SymTree codebook builder, joint-pair snap, closed-form readout refit.

Single-output 2-input neuron is the right testbed for univariate snap because
when we feed (x, x) both phi paths see the same input — the trained neuron
becomes a trainable approximation to *any* univariate function expressible
in the EML basis. For LLM probes we drive the projection externally so we
fit (input_scalar) -> (output_scalar) traces directly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, List, Sequence, Tuple, Optional

import torch
from torch import Tensor, nn


# ------- signed-log primitives ----------------------------------------------

LMAX: float = 700.0
LMIN: float = -30.0
NEG_INF: float = -1e30


@dataclass
class SignedLog:
    sign: Tensor
    l_mag: Tensor

    def real(self) -> Tensor:
        return self.sign * torch.exp(self.l_mag.clamp(max=LMAX))


def from_real(v: Tensor) -> SignedLog:
    s = torch.sign(v).detach()
    abs_v = torch.abs(v)
    safe = torch.where(abs_v > 0, abs_v, torch.ones_like(abs_v))
    l = torch.where(abs_v > 0, torch.log(safe), torch.full_like(abs_v, NEG_INF))
    return SignedLog(s, l.clamp(LMIN, LMAX))


def to_real(sl: SignedLog) -> Tensor:
    return sl.real()


def logabsdiff(la: Tensor, lb: Tensor) -> Tensor:
    hi = torch.maximum(la, lb)
    lo = torch.minimum(la, lb)
    delta = lo - hi
    safe_delta = torch.clamp(delta, max=-1e-30)
    inner = -torch.expm1(safe_delta)
    inner = torch.clamp(inner, min=1e-300)
    return hi + torch.log(inner)


def logeml(x: SignedLog, y: SignedLog) -> SignedLog:
    real_x = x.sign.detach() * torch.exp(x.l_mag)
    a_sign = torch.ones_like(real_x)
    a_l_mag = real_x.clamp(LMIN, LMAX)

    ly = y.l_mag
    b_sign = torch.sign(ly).detach()
    b_abs = torch.abs(ly)
    b_safe = torch.where(b_abs > 0, b_abs, torch.ones_like(b_abs))
    b_l_mag = torch.where(
        b_abs > 0, torch.log(b_safe), torch.full_like(b_abs, NEG_INF)
    ).clamp(LMIN, LMAX)

    same_sign = (a_sign * b_sign) > 0
    l_sub = logabsdiff(a_l_mag, b_l_mag)
    a_is_larger = a_l_mag >= b_l_mag
    sub_sign = torch.where(a_is_larger, a_sign, -a_sign)
    l_add = torch.logaddexp(a_l_mag, b_l_mag)
    add_sign = a_sign

    b_zero = b_sign == 0
    w_sign = torch.where(same_sign, sub_sign, add_sign)
    w_l_mag = torch.where(same_sign, l_sub, l_add)
    w_sign = torch.where(b_zero, a_sign, w_sign)
    w_l_mag = torch.where(b_zero, a_l_mag, w_l_mag)
    return SignedLog(w_sign, w_l_mag.clamp(LMIN, LMAX))


def naive_eml(x: Tensor, y: Tensor) -> Tensor:
    return torch.exp(x) - torch.log(torch.abs(y) + 1e-300)


# ------- BSpline ------------------------------------------------------------


class BSpline1D(nn.Module):
    def __init__(self, n_knots: int = 16, lo: float = -3.0, hi: float = 3.0):
        super().__init__()
        self.n_knots = n_knots
        self.register_buffer("lo", torch.tensor(lo))
        self.register_buffer("hi", torch.tensor(hi))
        self.values = nn.Parameter(torch.zeros(n_knots))

    def forward(self, x: Tensor) -> Tensor:
        u = (x - self.lo) / (self.hi - self.lo)
        u = u.clamp(0.0, 1.0) * (self.n_knots - 1)
        i0 = u.floor().long().clamp(0, self.n_knots - 2)
        t = u - i0.to(u.dtype)
        i_m1 = (i0 - 1).clamp(0, self.n_knots - 1)
        i_p1 = (i0 + 1).clamp(0, self.n_knots - 1)
        i_p2 = (i0 + 2).clamp(0, self.n_knots - 1)
        p0 = self.values[i_m1]
        p1 = self.values[i0]
        p2 = self.values[i_p1]
        p3 = self.values[i_p2]
        t2 = t * t
        t3 = t2 * t
        return 0.5 * (
            (2.0 * p1)
            + (-p0 + p2) * t
            + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
            + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
        )

    def sample(self, n: int = 128) -> tuple[Tensor, Tensor]:
        x = torch.linspace(self.lo.item(), self.hi.item(), n)
        with torch.no_grad():
            y = self.forward(x)
        return x, y


# ------- SymTree + codebook -------------------------------------------------


@dataclass
class SymTree:
    kind: str
    value: str = ""
    left: Optional["SymTree"] = None
    right: Optional["SymTree"] = None

    def pretty(self) -> str:
        if self.kind == "leaf":
            return self.value
        return f"eml({self.left.pretty()}, {self.right.pretty()})"

    def eval_1d(self, x: Tensor) -> Tensor:
        if self.kind == "leaf":
            if self.value == "1":
                return torch.ones_like(x)
            if self.value == "x":
                return x
            if self.value == "-x":
                return -x
            if self.value == "2x":
                return 2.0 * x
            if self.value == "x/2":
                return 0.5 * x
            raise ValueError(f"unknown leaf: {self.value}")
        lx = self.left.eval_1d(x)
        ly = self.right.eval_1d(x)
        return naive_eml(lx, ly)

    def depth(self) -> int:
        if self.kind == "leaf":
            return 0
        return 1 + max(self.left.depth(), self.right.depth())


@dataclass
class CodebookEntry:
    tree: SymTree
    values: Tensor
    pretty: str


def _all_trees(depth: int, leaves: Tuple[str, ...]) -> List[SymTree]:
    if depth == 0:
        return [SymTree("leaf", value=v) for v in leaves]
    subs = _all_trees(depth - 1, leaves)
    trees: List[SymTree] = list(subs)
    for left in subs:
        for right in subs:
            trees.append(SymTree("eml", left=left, right=right))
    seen: dict[str, SymTree] = {}
    for t in trees:
        seen.setdefault(t.pretty(), t)
    return list(seen.values())


def build_codebook(
    depth: int = 2,
    lo: float = -3.0,
    hi: float = 3.0,
    n_samples: int = 128,
    drop_nonfinite: bool = True,
    max_abs: float = 50.0,
    leaves: Tuple[str, ...] = ("1", "x", "-x"),
) -> tuple[Tensor, List[CodebookEntry]]:
    grid = torch.linspace(lo, hi, n_samples)
    trees = _all_trees(depth, leaves)
    entries: List[CodebookEntry] = []
    for t in trees:
        with torch.no_grad():
            try:
                v = t.eval_1d(grid)
            except Exception:
                continue
        if drop_nonfinite and not torch.isfinite(v).all():
            continue
        if torch.abs(v).max().item() > max_abs:
            continue
        entries.append(CodebookEntry(tree=t, values=v, pretty=t.pretty()))
    return grid, entries


# ------- EML neuron (depth-1, fits one univariate target via 2 splines) ----


class EMLKANNeuron(nn.Module):
    def __init__(
        self,
        n_knots: int = 16,
        lo: float = -3.0,
        hi: float = 3.0,
        init_phi_x: Optional[SymTree] = None,
        init_phi_y: Optional[SymTree] = None,
        alpha_init: float = 0.0,  # sigmoid(0) = 0.5
    ):
        super().__init__()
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
        self.logit_alpha = nn.Parameter(torch.tensor(alpha_init))

    @property
    def alpha(self) -> Tensor:
        return torch.sigmoid(self.logit_alpha)

    def forward(self, x: Tensor, y: Tensor) -> Tensor:
        u = self.phi_x(x)
        v = self.phi_y(y)
        sl_u = from_real(u)
        sl_v = from_real(v)
        eml_out = to_real(logeml(sl_u, sl_v))
        fallback = self.fb_x(x) + self.fb_y(y)
        a = self.alpha
        return a * eml_out + (1.0 - a) * fallback


# ------- Stack (parallel neurons + linear proj/readout) --------------------


def default_presets() -> List[Tuple[SymTree, SymTree]]:
    _X = SymTree(kind="leaf", value="x")
    _ONE = SymTree(kind="leaf", value="1")
    _NEGX = SymTree(kind="leaf", value="-x")
    _EML_1_1 = SymTree(kind="eml", left=_ONE, right=_ONE)
    _EML_X_1 = SymTree(kind="eml", left=_X, right=_ONE)  # exp(x)
    return [
        (_X, _X),           # eml(x, x) = exp(x) - log|x|
        (_X, _EML_1_1),     # eml(x, e) = exp(x) - 1
        (_ONE, _X),         # eml(1, x) = e - log|x|
        (_ONE, _EML_X_1),   # eml(1, exp(x)) = e - x  (linear)
        (_NEGX, _X),        # eml(-x, x) = exp(-x) - log|x|
        (_NEGX, _EML_1_1),  # eml(-x, e) = exp(-x) - 1
    ]


class EMLKANStack(nn.Module):
    """Parallel stack: n_vars -> 2*N_NEURONS proj -> N neurons -> linear readout -> 1."""

    def __init__(
        self,
        n_vars: int = 1,
        n_neurons: int = 16,
        n_knots: int = 16,
        lo: float = -3.0,
        hi: float = 3.0,
        alpha_init: float = 0.0,
    ):
        super().__init__()
        self.n_vars = n_vars
        self.n_neurons = n_neurons
        self.lo, self.hi = lo, hi
        presets = default_presets()
        self.neurons = nn.ModuleList(
            [
                EMLKANNeuron(
                    n_knots=n_knots,
                    lo=lo,
                    hi=hi,
                    init_phi_x=presets[k % len(presets)][0],
                    init_phi_y=presets[k % len(presets)][1],
                    alpha_init=alpha_init,
                )
                for k in range(n_neurons)
            ]
        )
        self.proj = nn.Linear(n_vars, 2 * n_neurons, bias=True)
        self.readout = nn.Linear(n_neurons, 1, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        proj = self.proj(x).clamp(self.lo, self.hi)
        outs = []
        for k, neu in enumerate(self.neurons):
            u = proj[:, 2 * k]
            v = proj[:, 2 * k + 1]
            outs.append(neu(u, v))
        stacked = torch.stack(outs, dim=1)
        return self.readout(stacked).squeeze(-1)

    @property
    def alphas(self) -> List[float]:
        return [float(neu.alpha.item()) for neu in self.neurons]


# ------- Crystal stack (snapped + readout-refit) ----------------------------


class _FrozenSymNeuron(nn.Module):
    def __init__(self, sym_phi_x: SymTree, sym_phi_y: SymTree, lo: float, hi: float):
        super().__init__()
        self.sym_phi_x = sym_phi_x
        self.sym_phi_y = sym_phi_y
        self.lo, self.hi = lo, hi

    def forward(self, u: Tensor, v: Tensor) -> Tensor:
        u = u.clamp(self.lo, self.hi)
        v = v.clamp(self.lo, self.hi)
        return naive_eml(self.sym_phi_x.eval_1d(u), self.sym_phi_y.eval_1d(v))


class CrystallizedStack(nn.Module):
    def __init__(self, cont: EMLKANStack, snaps: List[dict]):
        super().__init__()
        self.lo, self.hi = cont.lo, cont.hi
        self.proj = nn.Linear(cont.proj.in_features, cont.proj.out_features)
        self.readout = nn.Linear(cont.readout.in_features, cont.readout.out_features)
        with torch.no_grad():
            self.proj.weight.copy_(cont.proj.weight)
            self.proj.bias.copy_(cont.proj.bias)
            self.readout.weight.copy_(cont.readout.weight)
            self.readout.bias.copy_(cont.readout.bias)
        self.n_neurons = cont.n_neurons
        self.sym_neurons = nn.ModuleList(
            [
                _FrozenSymNeuron(s["sym_phi_x"], s["sym_phi_y"], cont.lo, cont.hi)
                for s in snaps
            ]
        )
        self.snaps = snaps
        alphas = [float(neu.alpha.item()) for neu in cont.neurons]
        with torch.no_grad():
            for k, a in enumerate(alphas):
                self.readout.weight[:, k] = self.readout.weight[:, k] * a
        self.alphas = alphas

    def forward(self, x: Tensor) -> Tensor:
        proj = self.proj(x).clamp(self.lo, self.hi)
        outs = []
        for k, sn in enumerate(self.sym_neurons):
            u = proj[:, 2 * k]
            v = proj[:, 2 * k + 1]
            outs.append(sn(u, v))
        stacked = torch.stack(outs, dim=1)
        return self.readout(stacked).squeeze(-1)

    def pretty_summary(self, top_k: int = 4) -> str:
        # Sort neurons by |readout coefficient| and report top contributors only.
        w = self.readout.weight.detach().abs().squeeze(0).cpu().numpy().tolist()
        idx = sorted(range(len(w)), key=lambda i: -w[i])[:top_k]
        bits = []
        for k in idx:
            s = self.snaps[k]
            bits.append(
                f"n{k}[w={w[k]:.2g},α={self.alphas[k]:.2f}]: "
                f"eml({s['pretty_x']},{s['pretty_y']})"
            )
        return " | ".join(bits)


# ------- snap pipeline ------------------------------------------------------


def crystallize_neuron(
    neuron: EMLKANNeuron, entries: Sequence[CodebookEntry]
) -> dict:
    n = entries[0].values.shape[0]
    _, y_phi_x = neuron.phi_x.sample(n=n)
    _, y_phi_y = neuron.phi_y.sample(n=n)
    target = naive_eml(y_phi_x, y_phi_y)
    target_finite = torch.isfinite(target).all()
    if not target_finite:
        # nearest-neighbour fallback
        best_x_idx, best_y_idx, best_x_mse, best_y_mse = 0, 0, math.inf, math.inf
        for i, e in enumerate(entries):
            mx = float(((y_phi_x - e.values) ** 2).mean().item())
            my = float(((y_phi_y - e.values) ** 2).mean().item())
            if mx < best_x_mse:
                best_x_mse, best_x_idx = mx, i
            if my < best_y_mse:
                best_y_mse, best_y_idx = my, i
        return {
            "x_idx": best_x_idx,
            "y_idx": best_y_idx,
            "joint_mse": math.inf,
            "ind_mse_x": best_x_mse,
            "ind_mse_y": best_y_mse,
        }
    best_mse = math.inf
    best_i = best_j = 0
    for i, ex in enumerate(entries):
        for j, ey in enumerate(entries):
            pred = naive_eml(ex.values, ey.values)
            if not torch.isfinite(pred).all():
                continue
            mse = float(((pred - target) ** 2).mean().item())
            if mse < best_mse:
                best_mse, best_i, best_j = mse, i, j
    return {
        "x_idx": best_i,
        "y_idx": best_j,
        "joint_mse": best_mse,
        "ind_mse_x": float(((y_phi_x - entries[best_i].values) ** 2).mean().item()),
        "ind_mse_y": float(((y_phi_y - entries[best_j].values) ** 2).mean().item()),
    }


def crystallize_stack(
    cont: EMLKANStack, entries: List[CodebookEntry]
) -> CrystallizedStack:
    snaps = []
    for neu in cont.neurons:
        info = crystallize_neuron(neu, entries)
        ex, ey = entries[info["x_idx"]], entries[info["y_idx"]]
        snaps.append(
            dict(
                sym_phi_x=ex.tree,
                sym_phi_y=ey.tree,
                pretty_x=ex.pretty,
                pretty_y=ey.pretty,
                joint_mse=info["joint_mse"],
                ind_mse_x=info["ind_mse_x"],
                ind_mse_y=info["ind_mse_y"],
            )
        )
    return CrystallizedStack(cont=cont, snaps=snaps)


@torch.no_grad()
def refit_crystal_readout(cstack: CrystallizedStack, x_train: Tensor, y_train: Tensor) -> None:
    proj = cstack.proj(x_train).clamp(cstack.lo, cstack.hi)
    feats = []
    for k, sn in enumerate(cstack.sym_neurons):
        u = proj[:, 2 * k]
        v = proj[:, 2 * k + 1]
        feats.append(sn(u, v))
    F = torch.stack(feats, dim=1)
    if not torch.isfinite(F).all():
        # Mask non-finite columns by setting their weight to 0.
        good = torch.isfinite(F).all(dim=0)
        if good.sum() == 0:
            return
        F = F[:, good]
    else:
        good = torch.ones(F.shape[1], dtype=torch.bool)
    ones = torch.ones(F.shape[0], 1, dtype=F.dtype, device=F.device)
    A = torch.cat([F, ones], dim=1)
    try:
        sol = torch.linalg.lstsq(A, y_train.unsqueeze(1)).solution.squeeze(-1)
    except Exception:
        return
    if not torch.isfinite(sol).all():
        return
    w = sol[:-1]
    b = sol[-1]
    full_w = torch.zeros(cstack.n_neurons, dtype=w.dtype, device=w.device)
    full_w[good] = w
    cstack.readout.weight.data.copy_(full_w.view(1, -1))
    cstack.readout.bias.data.copy_(b.view(1))


# ------- training driver ----------------------------------------------------


@dataclass
class TrainConfig:
    n_neurons: int = 16
    n_knots: int = 16
    lo: float = -3.0
    hi: float = 3.0
    lr: float = 3e-2
    grad_clip: float = 5.0
    budget_s: float = 10.0
    alpha_init: float = 0.0
    seed: int = 42
    verbose: bool = False


def train_continuous(
    x_train: Tensor,
    y_train: Tensor,
    cfg: TrainConfig,
    n_vars: int = 1,
) -> EMLKANStack:
    """Three-phase training (40/40/20). Phase1: fb only, α≈0.02.
    Phase2: φ only, α≈0.80. Phase3: joint."""
    import time

    torch.manual_seed(cfg.seed)
    model = EMLKANStack(
        n_vars=n_vars,
        n_neurons=cfg.n_neurons,
        n_knots=cfg.n_knots,
        lo=cfg.lo,
        hi=cfg.hi,
        alpha_init=cfg.alpha_init,
    )

    def set_phase(phase: int) -> None:
        for neu in model.neurons:
            phi_train = phase != 1
            fb_train = phase != 2
            alpha_train = phase == 3
            neu.phi_x.values.requires_grad_(phi_train)
            neu.phi_y.values.requires_grad_(phi_train)
            neu.fb_x.values.requires_grad_(fb_train)
            neu.fb_y.values.requires_grad_(fb_train)
            neu.logit_alpha.requires_grad_(alpha_train)
            if phase == 1:
                neu.logit_alpha.data.fill_(-4.0)
            elif phase == 2:
                neu.logit_alpha.data.fill_(1.4)

    t0 = time.time()
    p1_end = t0 + cfg.budget_s * 0.40
    p2_end = t0 + cfg.budget_s * 0.80
    t_end = t0 + cfg.budget_s

    set_phase(1)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
    phase = 1
    step = 0
    best_loss = math.inf
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    while time.time() < t_end:
        now = time.time()
        if phase == 1 and now >= p1_end:
            phase = 2
            set_phase(2)
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)
        elif phase == 2 and now >= p2_end:
            phase = 3
            set_phase(3)
            opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=cfg.lr)

        opt.zero_grad()
        y_hat = model(x_train)
        loss = nn.functional.mse_loss(y_hat, y_train)
        if torch.isnan(loss) or torch.isinf(loss):
            break
        loss.backward()
        nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad],
            max_norm=cfg.grad_clip,
        )
        opt.step()
        if loss.item() < best_loss:
            best_loss = loss.item()
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        step += 1
        if cfg.verbose and step % 50 == 0:
            print(f"  step={step} phase={phase} loss={loss.item():.3e}")

    model.load_state_dict(best_state)
    return model


def fit_and_snap(
    x_train: Tensor,
    y_train: Tensor,
    cfg: TrainConfig,
    codebook_depth: int = 1,
    codebook_leaves: Tuple[str, ...] = ("1", "x", "-x"),
    n_vars: int = 1,
) -> dict:
    """One-shot: train continuous, snap, refit readout, return summary dict."""
    cont = train_continuous(x_train, y_train, cfg, n_vars=n_vars)
    _, entries = build_codebook(
        depth=codebook_depth,
        lo=cfg.lo,
        hi=cfg.hi,
        n_samples=128,
        leaves=codebook_leaves,
    )
    crystal = crystallize_stack(cont, entries)
    refit_crystal_readout(crystal, x_train, y_train)

    with torch.no_grad():
        cont_pred = cont(x_train)
        crys_pred = crystal(x_train)
        cont_mse = float(((cont_pred - y_train) ** 2).mean().item())
        crys_mse = float(((crys_pred - y_train) ** 2).mean().item())
    return dict(
        cont_model=cont,
        crystal_model=crystal,
        cont_mse=cont_mse,
        crys_mse=crys_mse,
        n_codebook=len(entries),
        snap_summary=crystal.pretty_summary(top_k=4),
        alphas=cont.alphas,
    )
