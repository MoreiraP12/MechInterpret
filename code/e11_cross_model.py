"""E11: cross-model generalization.

Run the E3-style LN per-channel univariate diagnostic + E6-style single-tree
recovery on additional models:
  - Pythia-160m  (EleutherAI, RoPE, parallel residual)
  - distilgpt2   (similar arch to GPT-2)

For each model:
  - find all LayerNorm modules
  - capture (input, output) on calibration text
  - compute per-channel r²
  - on top-K channels: fit single-tree EML closed form via the E6 recipe

Report: across models, is LN per-channel univariate? Is per-tree recovery
similar to GPT-2?

NOTE: Pythia uses LayerNorm same as GPT-2; OPT uses LayerNorm; some newer
models use RMSNorm which is not technically LN but similarly per-channel.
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

from e3_layernorm_dyt import per_channel_univariate_R2, normalize_to_unit, split_train_test
from e6_full_codebook_ln import build_full_codebook, best_codebook_match


DEVICE = torch.device("cpu")
CALIBRATION_TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 6,
    "Call me Ishmael. Some years ago, never mind how long precisely, having "
    "little or no money in my purse, and nothing particular to interest me on "
    "shore, I thought I would sail about a little and see the watery part of "
    "the world. " * 3,
    "It was the best of times, it was the worst of times, it was the age of "
    "wisdom, it was the age of foolishness. " * 4,
    "All happy families are alike; each unhappy family is unhappy in its own way. " * 4,
    "Mr and Mrs Dursley, of number four, Privet Drive, were proud to say "
    "that they were perfectly normal, thank you very much. " * 3,
    "In a hole in the ground there lived a hobbit. " * 4,
]


def load_model_and_norm_modules(model_name: str):
    """Return (model, tok, list_of_(name, ln_module))."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name).to(DEVICE).eval()

    norms = []
    # Find LN-like modules: torch.nn.LayerNorm.
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.LayerNorm):
            norms.append((name, mod))
        # Some models use other norm classes; handle GPTNeoXLayerNorm etc.
        elif "LayerNorm" in type(mod).__name__:
            norms.append((name, mod))
    return model, tok, norms


@torch.no_grad()
def collect_ln_io(model, tok, ln_module, token_limit: int = 4000):
    captured = {"in": [], "out": []}

    def hook(mod, inputs, output):
        captured["in"].append(inputs[0].detach().reshape(-1, inputs[0].shape[-1]))
        captured["out"].append(output.detach().reshape(-1, output.shape[-1]))

    h = ln_module.register_forward_hook(hook)
    try:
        n = 0
        for text in CALIBRATION_TEXTS:
            ids = tok(text, return_tensors="pt", truncation=True, max_length=1024).input_ids.to(DEVICE)
            model(ids)
            n += ids.shape[-1]
            if n >= token_limit:
                break
    finally:
        h.remove()
    X = torch.cat(captured["in"], dim=0)
    Y = torch.cat(captured["out"], dim=0)
    return X, Y


def probe_model(model_name: str, codebook, grid, max_lns: int = 4, top_k: int = 16):
    print(f"\n=== {model_name} ===")
    try:
        model, tok, norms = load_model_and_norm_modules(model_name)
    except Exception as e:
        print(f"  FAILED to load: {e}")
        return None
    H = None
    for name, m in norms:
        if hasattr(m, "weight") and m.weight is not None:
            H = m.weight.shape[0]
            break
    print(f"  loaded {model_name}: {len(norms)} norm modules, hidden_dim={H}")

    # Pick a sample of LNs across depth.
    if len(norms) <= max_lns:
        sample = norms
    else:
        idxs = [0, len(norms) // 3, 2 * len(norms) // 3, len(norms) - 1][:max_lns]
        sample = [norms[i] for i in idxs]

    results = []
    for name, ln in sample:
        try:
            X, Y = collect_ln_io(model, tok, ln, token_limit=4000)
        except Exception as e:
            print(f"  {name}: capture failed ({e})")
            continue
        H_ln = X.shape[1]
        if H_ln < 4:  # too small to be interesting
            continue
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
            snaps.append(dict(channel=int(c), r2=float(r2[c].item()), test_mse=b["test_mse"], form=b["repr"]))
        n_strong_001 = sum(1 for s in snaps if s["test_mse"] < 0.01)
        n_strong_005 = sum(1 for s in snaps if s["test_mse"] < 0.05)
        result = dict(
            name=name, hidden_dim=H_ln, n_tokens=int(X.shape[0]),
            r2_gt_0_9=n_uni_high, r2_gt_0_5=n_uni_med, total_channels=H_ln,
            n_probed=len(snaps), strong_lt_001=n_strong_001, strong_lt_005=n_strong_005,
            best_test_mse=min((s["test_mse"] for s in snaps), default=float("inf")),
        )
        print(f"  {name}: H={H_ln} tokens={result['n_tokens']} "
              f"r²>0.9: {n_uni_high}/{H_ln} ({100*n_uni_high/H_ln:.0f}%); "
              f"probed={len(snaps)} strong<0.01: {n_strong_001}/{len(snaps)} "
              f"<0.05: {n_strong_005}/{len(snaps)}", flush=True)
        results.append(result)
    return dict(model=model_name, hidden_dim=H, n_norms=len(norms), per_ln=results)


def main():
    out_path = ROOT.parent / "results" / "e11_cross_model.tsv"
    json_path = ROOT.parent / "results" / "e11_cross_model.json"
    out_path.parent.mkdir(exist_ok=True)

    print("Building depth-4 codebook…")
    codebook, grid = build_full_codebook(max_depth=4)
    print(f"  {len(codebook)} entries")

    MODELS = [
        "gpt2",                          # baseline
        "distilgpt2",                    # smaller GPT-2 variant
        "EleutherAI/pythia-160m",        # different family
        "EleutherAI/pythia-410m",        # bigger Pythia
    ]
    all_results = []
    rows = ["model\tnorm_name\tH\tr²>0.9\tr²>0.5\tn_probed\tstrong<0.01\tstrong<0.05\tbest_mse"]
    for m in MODELS:
        r = probe_model(m, codebook, grid, max_lns=4, top_k=16)
        if r is None:
            continue
        all_results.append(r)
        for ln_r in r["per_ln"]:
            rows.append(
                f"{m}\t{ln_r['name']}\t{ln_r['hidden_dim']}\t{ln_r['r2_gt_0_9']}\t"
                f"{ln_r['r2_gt_0_5']}\t{ln_r['n_probed']}\t{ln_r['strong_lt_001']}\t"
                f"{ln_r['strong_lt_005']}\t{ln_r['best_test_mse']:.2e}"
            )

    with open(out_path, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    with open(json_path, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nresults: {out_path}, {json_path}")


if __name__ == "__main__":
    main()
