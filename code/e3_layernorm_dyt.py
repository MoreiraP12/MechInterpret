"""E3: LayerNorm DyT validation via EML snap (revised, two-tier).

For each LayerNorm in pretrained GPT-2 small (layers 0,3,6,9,11; ln_1, ln_2,
ln_f), we:
  1. Capture (input, output) pairs across calibration text (~6k tokens)
  2. Compute per-channel univariate r² between same-channel input and output
  3. For the top-K channels by r², run BOTH:
       Tier A: single-neuron snap → strong-success regime: one closed form
       Tier B: multi-neuron basis pursuit (N=8) → moderate-success regime:
               linear combo of EML primitives
  4. Report per-LayerNorm:
       - n_recovered_strong (Tier A test_mse < 1% of σ²(y))
       - n_recovered_moderate (Tier B test_mse < 1% of σ²(y))
       - top-3 channels (by Tier-B fit) with their closed-form snaps

Threshold is in normalized scale: we rescale (x_c, y_c) so y_c has unit
std. So MSE < 0.01 means "the recovered closed form explains > 99% of
the variance." This is a meaningful interpretability claim.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from eml_single import fit_and_snap_single
from eml_core import (
    TrainConfig, fit_and_snap, build_codebook, naive_eml,
)


DEVICE = torch.device("cpu")


def load_gpt2():
    from transformers import GPT2LMHeadModel, GPT2Tokenizer
    tok = GPT2Tokenizer.from_pretrained("gpt2")
    model = GPT2LMHeadModel.from_pretrained("gpt2").to(DEVICE).eval()
    return model, tok


# Longer calibration to get richer per-channel statistics.
CALIBRATION_TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 6,
    "In a hole in the ground there lived a hobbit. Not a nasty dirty wet hole, "
    "filled with the ends of worms and an oozy smell, nor yet a dry bare sandy "
    "hole with nothing in it to sit down on or to eat: it was a hobbit-hole, "
    "and that means comfort. " * 3,
    "Call me Ishmael. Some years ago, never mind how long precisely, having "
    "little or no money in my purse, and nothing particular to interest me on "
    "shore, I thought I would sail about a little and see the watery part of "
    "the world. " * 3,
    "It was the best of times, it was the worst of times, it was the age of "
    "wisdom, it was the age of foolishness, it was the epoch of belief, it was "
    "the epoch of incredulity, it was the season of light, it was the season "
    "of darkness, it was the spring of hope, it was the winter of despair. " * 2,
    "The sky above the port was the color of television, tuned to a dead "
    "channel. All this happened, more or less. The war parts, anyway, are "
    "pretty much true. One guy I knew really was shot for taking a teapot "
    "that wasn't his. " * 3,
    "All happy families are alike; each unhappy family is unhappy in its own "
    "way. Everything was in confusion in the Oblonskys' house. The wife had "
    "discovered that the husband was carrying on an intrigue with a French "
    "girl, who had been a governess in their family, and she had announced "
    "to her husband that she could not go on living in the same house with "
    "him. " * 2,
    "It is a truth universally acknowledged, that a single man in possession "
    "of a good fortune, must be in want of a wife. However little known the "
    "feelings or views of such a man may be on his first entering a "
    "neighbourhood, this truth is so well fixed in the minds of the surrounding "
    "families, that he is considered the rightful property of some one or other "
    "of their daughters. " * 2,
    "Mr and Mrs Dursley, of number four, Privet Drive, were proud to say that "
    "they were perfectly normal, thank you very much. They were the last "
    "people you'd expect to be involved in anything strange or mysterious, "
    "because they just didn't hold with such nonsense. " * 3,
]


@torch.no_grad()
def collect_layernorm_io(
    model, tok, layer_idx: int, ln_kind: str = "ln_1", token_limit: int = 6000,
):
    if ln_kind == "ln_f":
        ln = model.transformer.ln_f
    elif ln_kind == "ln_1":
        ln = model.transformer.h[layer_idx].ln_1
    elif ln_kind == "ln_2":
        ln = model.transformer.h[layer_idx].ln_2
    else:
        raise ValueError(ln_kind)

    captured = {"in": [], "out": []}

    def hook(module, inputs, output):
        x_in = inputs[0].detach()
        captured["in"].append(x_in.reshape(-1, x_in.shape[-1]))
        captured["out"].append(output.detach().reshape(-1, output.shape[-1]))

    h = ln.register_forward_hook(hook)
    try:
        n_tokens = 0
        for text in CALIBRATION_TEXTS:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(DEVICE)
            model(ids)
            n_tokens += ids.shape[-1]
            if n_tokens >= token_limit:
                break
    finally:
        h.remove()
    X = torch.cat(captured["in"], dim=0)
    Y = torch.cat(captured["out"], dim=0)
    return X, Y


def per_channel_univariate_R2(X: Tensor, Y: Tensor) -> Tensor:
    eps = 1e-12
    xc = X - X.mean(0, keepdim=True)
    yc = Y - Y.mean(0, keepdim=True)
    num = (xc * yc).sum(0)
    den = (xc.pow(2).sum(0).sqrt() * yc.pow(2).sum(0).sqrt() + eps)
    r = num / den
    return r.pow(2)


def normalize_to_unit(x: Tensor, y: Tensor):
    """Rescale x to ~3-sigma fits in [-2.5, 2.5], y to unit std centered at 0.
    Returns x_norm, y_norm, plus the rescaling info for closed-form recovery
    in original units.
    """
    x_med = x.median()
    x_std = x.std() + 1e-8
    sx = 2.5 / 3.0
    x_norm = (x - x_med) / x_std * sx
    y_med = y.median()
    y_std = y.std() + 1e-8
    y_norm = (y - y_med) / y_std
    return x_norm, y_norm, dict(x_med=float(x_med), x_std=float(x_std), sx=sx,
                                y_med=float(y_med), y_std=float(y_std))


def split_train_test(x: Tensor, y: Tensor, frac_test: float = 0.25):
    n = x.numel()
    perm = torch.randperm(n, generator=torch.Generator().manual_seed(0))
    n_te = int(n * frac_test)
    te = perm[:n_te]
    tr = perm[n_te:]
    return x[tr], y[tr], x[te], y[te]


def snap_channel_tier_a(x_tr, y_tr, x_te, y_te):
    """Tier A: single-neuron snap. Budget-tight per LN-channel (real LN
    data is plentiful so 1.5s is enough)."""
    best = None
    best_d = None
    for depth in [2]:  # Depth-2 is the most expressive in our budget.
        for seed in [42]:
            r = fit_and_snap_single(
                x_tr, y_tr,
                budget_s=1.5,
                codebook_depth=depth,
                leaves=("1", "x", "-x"),
                seed=seed,
                no_fallback=True,
            )
            if not torch.isfinite(r["crystal_pred"]).all():
                continue
            if best is None or r["joint_mse"] < best["joint_mse"]:
                best = r
                best_d = depth
    if best is None:
        return dict(test_mse=float("inf"), joint_mse=float("inf"), form="FAIL", depth=None)
    _, entries = build_codebook(depth=best_d, lo=-3.0, hi=3.0, n_samples=128, leaves=("1", "x", "-x"))
    by_pretty = {e.pretty: e.tree for e in entries}
    tx = by_pretty.get(best["pretty_x"])
    ty = by_pretty.get(best["pretty_y"])
    if tx is None or ty is None:
        return dict(test_mse=float("inf"), joint_mse=best["joint_mse"], form="MISSING", depth=best_d)
    with torch.no_grad():
        u = (best["a1"] * x_te + best["b1"]).clamp(-3.0, 3.0)
        v = (best["a2"] * x_te + best["b2"]).clamp(-3.0, 3.0)
        feat = naive_eml(tx.eval_1d(u), ty.eval_1d(v))
        if not torch.isfinite(feat).all():
            return dict(test_mse=float("inf"), joint_mse=best["joint_mse"], form="NONFIN", depth=best_d)
        pred = best["w"] * feat + best["b"]
        tmse = float(((pred - y_te) ** 2).mean().item())
    form = (
        f"{best['w']:+.3g}*eml({best['pretty_x']}({best['a1']:+.3g}x{best['b1']:+.3g}),"
        f"{best['pretty_y']}({best['a2']:+.3g}x{best['b2']:+.3g})){best['b']:+.3g}"
    )
    return dict(test_mse=tmse, joint_mse=best["joint_mse"], form=form, depth=best_d)


def snap_channel_tier_b(x_tr, y_tr, x_te, y_te):
    """Tier B: multi-neuron N=8, depth-1 codebook (per E1 best recipe)."""
    cfg = TrainConfig(n_neurons=8, n_knots=16, budget_s=3.0, alpha_init=0.0)
    res = fit_and_snap(
        x_tr.unsqueeze(-1), y_tr,
        cfg, codebook_depth=1, n_vars=1,
    )
    with torch.no_grad():
        pred = res["crystal_model"](x_te.unsqueeze(-1))
        tmse = float(((pred - y_te) ** 2).mean().item())
    return dict(test_mse=tmse, snap=res["snap_summary"])


def run_one_layernorm(model, tok, layer_idx, ln_kind, top_k=16):
    X, Y = collect_layernorm_io(model, tok, layer_idx=layer_idx, ln_kind=ln_kind, token_limit=6000)
    n_tokens = X.shape[0]
    r2 = per_channel_univariate_R2(X, Y)
    top = torch.argsort(r2, descending=True)[:top_k]

    n_uni_high = int((r2 > 0.9).sum().item())
    n_uni_med = int((r2 > 0.5).sum().item())

    per_channel = []
    for c in top.tolist():
        x_c = X[:, c]
        y_c = Y[:, c]
        # Skip channels where input has near-zero variance (constant).
        if x_c.std().item() < 1e-6 or y_c.std().item() < 1e-6:
            continue
        xn, yn, _ = normalize_to_unit(x_c, y_c)
        x_tr, y_tr, x_te, y_te = split_train_test(xn, yn, frac_test=0.25)

        a = snap_channel_tier_a(x_tr, y_tr, x_te, y_te)
        b = snap_channel_tier_b(x_tr, y_tr, x_te, y_te)

        per_channel.append(dict(
            channel=int(c),
            r2=float(r2[c].item()),
            tierA_jmse=a["joint_mse"],
            tierA_tmse=a["test_mse"],
            tierA_form=a["form"],
            tierA_depth=a["depth"],
            tierB_tmse=b["test_mse"],
            tierB_form=b["snap"],
        ))

    n_strong = sum(1 for r in per_channel if r["tierA_tmse"] < 0.01)
    n_moderate = sum(1 for r in per_channel if r["tierB_tmse"] < 0.01)
    n_strong_05 = sum(1 for r in per_channel if r["tierA_tmse"] < 0.05)

    return dict(
        layer_idx=layer_idx,
        ln_kind=ln_kind,
        n_tokens=n_tokens,
        n_uni_high=n_uni_high,
        n_uni_med=n_uni_med,
        n_probed=len(per_channel),
        n_strong=n_strong,
        n_strong_05=n_strong_05,
        n_moderate=n_moderate,
        per_channel=per_channel,
    )


def main():
    out_path = ROOT.parent / "results" / "e3_layernorm.tsv"
    json_path = ROOT.parent / "results" / "e3_layernorm.json"
    out_path.parent.mkdir(exist_ok=True)

    print("loading gpt-2 small...")
    model, tok = load_gpt2()

    rows = []
    header = (
        "ln_id\tn_tokens\tr2>0.9_chans\tr2>0.5_chans\tn_probed\t"
        "tierA_strong<0.01\ttierA_strong<0.05\ttierB_moderate<0.01\t"
        "best_tierB_form"
    )
    print(header)
    rows.append(header)

    probes = [(i, "ln_1") for i in [0, 3, 6, 9, 11]] + \
             [(i, "ln_2") for i in [0, 6, 11]] + \
             [(0, "ln_f")]
    # 8 channels × 9 LNs × ~5s = ~6 min on M1 Pro CPU.
    TOP_K = 8

    all_summaries = []
    for layer_idx, ln_kind in probes:
        ln_id = f"L{layer_idx}.{ln_kind}"
        t0 = time.time()
        res = run_one_layernorm(model, tok, layer_idx, ln_kind, top_k=TOP_K)
        dt = time.time() - t0
        # Pick best Tier-B channel as the headline form.
        best_b = min(res["per_channel"], key=lambda r: r["tierB_tmse"]) if res["per_channel"] else None
        bb = (
            f"c={best_b['channel']} r2={best_b['r2']:.3f} tmseB={best_b['tierB_tmse']:.2e} "
            f"form={best_b['tierB_form']}"
        ) if best_b else "no probes"
        row = (
            f"{ln_id}\t{res['n_tokens']}\t{res['n_uni_high']}\t{res['n_uni_med']}\t"
            f"{res['n_probed']}\t{res['n_strong']}\t{res['n_strong_05']}\t"
            f"{res['n_moderate']}\t{bb}"
        )
        print(row, flush=True)
        rows.append(row)
        all_summaries.append(res)

    with open(out_path, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    with open(json_path, "w") as fh:
        json.dump(all_summaries, fh, indent=2)
    print(f"\nresults: {out_path}, {json_path}")


if __name__ == "__main__":
    main()
