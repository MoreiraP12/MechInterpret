"""E14: architecture × module-type per-channel-univariate scan.

For each model, probe:
  * every Norm-like module (LayerNorm, RMSNorm, Pythia GptNeoXLayerNorm, etc.)
    at a sample of depths (early / mid / late / final)
  * one MLP-block output
  * one attention output

For each, compute:
  * r²>0.9 fraction (per-channel univariate)
  * r²>0.5 fraction (loose univariate)
  * depth-4 EML strong-recovery rate on top-K channels by r²

Hypotheses to discriminate:
  H1: per-channel univariate is a *sequential residual* phenomenon
      (holds in GPT-2/OPT/Llama, fails in Pythia)
  H2: per-channel univariate is a *LN-specific* phenomenon
      (holds for LN regardless of arch, doesn't hold for RMSNorm)
  H3: per-channel univariate is a property of *all normalizations*
      regardless of architecture (universal)
  H4: per-channel univariate is specific to GPT-2's particular setup
      (fails everywhere else)

The matrix output discriminates these.

Models in this scan (all ≤ 1.5B for M1 Pro 16GB):
  * gpt2 (124M, sequential, LN)
  * gpt2-medium (355M, sequential, LN)
  * distilgpt2 (82M, sequential, LN)
  * facebook/opt-125m (sequential, LN)
  * EleutherAI/pythia-70m (parallel, LN)
  * EleutherAI/pythia-160m (parallel, LN)
  * EleutherAI/pythia-410m (parallel, LN)
  * HuggingFaceTB/SmolLM-135M (sequential, RMSNorm-Llama-style)
  * TinyLlama/TinyLlama-1.1B-Chat-v1.0 (sequential, RMSNorm)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
from torch import Tensor, nn

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from e6_full_codebook_ln import build_full_codebook, best_codebook_match
from e3_layernorm_dyt import per_channel_univariate_R2, normalize_to_unit, split_train_test


DEVICE = torch.device("cpu")

CALIBRATION_TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 6,
    "Call me Ishmael. Some years ago, never mind how long precisely, having "
    "little or no money in my purse, and nothing particular to interest me on "
    "shore, I thought I would sail about a little. " * 3,
    "It was the best of times, it was the worst of times, it was the age of "
    "wisdom, it was the age of foolishness. " * 4,
    "All happy families are alike; each unhappy family is unhappy in its own way. " * 4,
    "Mr and Mrs Dursley, of number four, Privet Drive, were proud to say "
    "that they were perfectly normal, thank you very much. " * 3,
    "In a hole in the ground there lived a hobbit. " * 4,
]


def load_model(model_name: str):
    """Return (model, tok, arch_meta) — meta includes architecture family."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).to(DEVICE).eval()
    return model, tok


def find_norm_modules(model):
    """Find all LayerNorm / RMSNorm-like modules. Returns list of (path, mod, kind)."""
    out = []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if "LayerNorm" in cls or "RMSNorm" in cls or "RMSnorm" in cls:
            out.append((name, mod, cls))
    return out


def find_mlp_outputs(model):
    """Find one MLP block per a few layers — uses the path containing '.mlp' suffix."""
    paths = []
    for name, mod in model.named_modules():
        # Heuristic: GPT-2 MLP is `transformer.h.{i}.mlp`, Pythia is `gpt_neox.layers.{i}.mlp`,
        # Llama is `model.layers.{i}.mlp`, OPT is `model.decoder.layers.{i}.fc2` end of MLP.
        last = name.split(".")[-1]
        if last in ("mlp", "feed_forward", "fc2"):
            paths.append((name, mod))
    return paths


def find_attention_outputs(model):
    """Find attention output modules.

    Different conventions:
      GPT-2: transformer.h.{i}.attn — the GPT2Attention module's output is the
             per-token attention contribution.
      Pythia: gpt_neox.layers.{i}.attention
      Llama: model.layers.{i}.self_attn
    """
    paths = []
    for name, mod in model.named_modules():
        last = name.split(".")[-1]
        if last in ("attn", "attention", "self_attn", "self_attention"):
            paths.append((name, mod))
    return paths


@torch.no_grad()
def capture_io(model, tok, target_mod, token_limit: int = 3000):
    """Run model on calibration texts and capture (X, Y) of target module."""
    captured = {"in": [], "out": []}

    def hook(mod, inputs, output):
        # Inputs may be empty tuple if all args were kwargs.
        if isinstance(inputs, tuple):
            if len(inputs) == 0:
                return
            x_in = inputs[0]
        else:
            x_in = inputs
        if x_in is None or not torch.is_tensor(x_in):
            return
        x_in = x_in.detach()
        # Some modules (attention) return tuples — take first element as activation.
        if isinstance(output, tuple):
            output = output[0]
        if output is None or not torch.is_tensor(output):
            return
        out = output.detach()
        if x_in.dim() >= 2:
            x_in = x_in.reshape(-1, x_in.shape[-1])
        if out.dim() >= 2:
            out = out.reshape(-1, out.shape[-1])
        captured["in"].append(x_in)
        captured["out"].append(out)

    h = target_mod.register_forward_hook(hook)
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
    if not captured["in"]:
        return None, None
    X = torch.cat(captured["in"], dim=0)
    Y = torch.cat(captured["out"], dim=0)
    return X, Y


def probe(X: Tensor, Y: Tensor, codebook, grid, top_k: int = 12) -> dict:
    """Compute univariate fraction + EML snap on top-K channels."""
    if X is None or Y is None:
        return None
    if X.shape != Y.shape:
        # If shapes differ (e.g. some intermediate), bail out — not interpretable as per-channel.
        return dict(error=f"shape mismatch in={tuple(X.shape)} out={tuple(Y.shape)}")
    H = X.shape[1]
    if H < 4 or X.shape[0] < 32:
        return None
    r2 = per_channel_univariate_R2(X, Y)
    n_uni_high = int((r2 > 0.9).sum().item())
    n_uni_med = int((r2 > 0.5).sum().item())
    top = torch.argsort(r2, descending=True)[:top_k]
    snaps = []
    for c in top.tolist():
        x_c, y_c = X[:, c], Y[:, c]
        if x_c.std().item() < 1e-6 or y_c.std().item() < 1e-6:
            continue
        xn, yn, _ = normalize_to_unit(x_c, y_c)
        x_tr, y_tr, x_te, y_te = split_train_test(xn, yn, frac_test=0.25)
        b = best_codebook_match(x_tr, y_tr, x_te, y_te, codebook, grid, slopes=(0.5, 1.0, 2.0, 4.0))
        if b is None:
            continue
        snaps.append(dict(channel=int(c), r2=float(r2[c].item()),
                          test_mse=b["test_mse"], form=b["repr"]))
    n_strong_001 = sum(1 for s in snaps if s["test_mse"] < 0.01)
    n_strong_005 = sum(1 for s in snaps if s["test_mse"] < 0.05)
    return dict(
        H=H, n_uni_high=n_uni_high, n_uni_med=n_uni_med,
        frac_uni_high=n_uni_high / H,
        n_probed=len(snaps),
        strong_001=n_strong_001, strong_005=n_strong_005,
        best_mse=min((s["test_mse"] for s in snaps), default=float("inf")),
    )


# Pick a few depth indices from a list of modules.
def sample_depths(names_and_mods, k: int = 4):
    n = len(names_and_mods)
    if n <= k:
        return names_and_mods
    # Indices: 0, n//3, 2*n//3, n-1
    idxs = sorted({0, n // 3, 2 * n // 3, n - 1})[:k]
    return [names_and_mods[i] for i in idxs]


def probe_model(model_name: str, codebook, grid):
    print(f"\n=== {model_name} ===", flush=True)
    try:
        model, tok = load_model(model_name)
    except Exception as e:
        print(f"  FAILED to load: {e}")
        return None
    # Sample norms.
    norms = find_norm_modules(model)
    mlps = find_mlp_outputs(model)
    attns = find_attention_outputs(model)
    norm_kinds = set(k for _, _, k in norms)
    print(f"  loaded: {len(norms)} norms ({norm_kinds}), {len(mlps)} mlps, {len(attns)} attns")

    norm_sample = sample_depths(norms, k=4)
    mlp_sample = sample_depths(mlps, k=1)  # just one — MLP is expected to fail
    attn_sample = sample_depths(attns, k=1)

    results = []
    for name, mod, kind in norm_sample:
        t0 = time.time()
        X, Y = capture_io(model, tok, mod, token_limit=3000)
        if X is None:
            continue
        r = probe(X, Y, codebook, grid, top_k=12)
        if r is None:
            continue
        r["module"] = name
        r["module_kind"] = kind
        r["module_type"] = "norm"
        r["runtime_s"] = time.time() - t0
        print(f"  [{kind:>18s}] {name}: H={r['H']} r²>0.9 {r['frac_uni_high']*100:.0f}% "
              f"strong<0.01 {r['strong_001']}/{r['n_probed']} <0.05 {r['strong_005']}/{r['n_probed']} "
              f"best={r['best_mse']:.2e} ({r['runtime_s']:.1f}s)", flush=True)
        results.append(r)
    for name, mod in mlp_sample:
        t0 = time.time()
        try:
            X, Y = capture_io(model, tok, mod, token_limit=3000)
        except Exception as e:
            print(f"  [MLP-out         ] {name}: capture failed ({e})", flush=True)
            continue
        if X is None:
            continue
        r = probe(X, Y, codebook, grid, top_k=12)
        if r is None or "error" in r:
            print(f"  [MLP-out         ] {name}: skipped ({r.get('error', 'no probe') if r else 'no probe'})", flush=True)
            continue
        r["module"] = name
        r["module_kind"] = type(mod).__name__
        r["module_type"] = "mlp"
        r["runtime_s"] = time.time() - t0
        print(f"  [MLP-out         ] {name}: H={r['H']} r²>0.9 {r['frac_uni_high']*100:.0f}% "
              f"strong<0.01 {r['strong_001']}/{r['n_probed']} ({r['runtime_s']:.1f}s)", flush=True)
        results.append(r)
    for name, mod in attn_sample:
        t0 = time.time()
        try:
            X, Y = capture_io(model, tok, mod, token_limit=3000)
        except Exception as e:
            print(f"  [Attn-out        ] {name}: capture failed ({e})", flush=True)
            continue
        if X is None:
            continue
        r = probe(X, Y, codebook, grid, top_k=12)
        if r is None or "error" in r:
            print(f"  [Attn-out        ] {name}: skipped ({r.get('error', 'no probe') if r else 'no probe'})", flush=True)
            continue
        r["module"] = name
        r["module_kind"] = type(mod).__name__
        r["module_type"] = "attn"
        r["runtime_s"] = time.time() - t0
        print(f"  [Attn-out        ] {name}: H={r['H']} r²>0.9 {r['frac_uni_high']*100:.0f}% "
              f"strong<0.01 {r['strong_001']}/{r['n_probed']} ({r['runtime_s']:.1f}s)", flush=True)
        results.append(r)
    del model
    return dict(model=model_name, results=results)


def main():
    out_tsv = ROOT.parent / "results" / "e14_arch_scan.tsv"
    out_json = ROOT.parent / "results" / "e14_arch_scan.json"
    out_tsv.parent.mkdir(exist_ok=True)

    print("Building depth-4 codebook…")
    codebook, grid = build_full_codebook(max_depth=4)
    print(f"  {len(codebook)} entries")

    MODELS = [
        # Sequential residual + LN
        "gpt2",
        "distilgpt2",
        "facebook/opt-125m",
        # Parallel residual + LN
        "EleutherAI/pythia-70m",
        "EleutherAI/pythia-160m",
        "EleutherAI/pythia-410m",
        # Sequential residual + RMSNorm (Llama-style modern)
        "HuggingFaceTB/SmolLM-135M",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ]

    rows = ["model\tmodule_type\tmodule_kind\tmodule\tH\tr²>0.9_frac\tr²>0.5_frac\tn_probed\tstrong<0.01\tstrong<0.05\tbest_mse"]
    all_results = []
    for m in MODELS:
        try:
            r = probe_model(m, codebook, grid)
        except Exception as e:
            print(f"  {m}: probe_model crashed ({e})", flush=True)
            continue
        if r is None:
            continue
        all_results.append(r)
        for sub in r["results"]:
            rows.append(
                f"{m}\t{sub['module_type']}\t{sub['module_kind']}\t{sub['module']}\t{sub['H']}\t"
                f"{sub['frac_uni_high']:.3f}\t{sub['n_uni_med']/sub['H']:.3f}\t{sub['n_probed']}\t"
                f"{sub['strong_001']}\t{sub['strong_005']}\t{sub['best_mse']:.2e}"
            )

    with open(out_tsv, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    with open(out_json, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nresults: {out_tsv}, {out_json}")


if __name__ == "__main__":
    main()
