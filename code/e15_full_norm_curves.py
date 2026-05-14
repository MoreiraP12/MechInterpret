"""E15: full per-norm univariate-fraction curves.

For every Norm-like module in each model, capture (X, Y), compute the
per-channel r² between same-channel input and output, and report the
fraction with r² > {0.5, 0.9, 0.99}.

Skip the EML snap — we already established (E6, E14) that strong recovery
follows r². The cheap diagnostic is r² alone, and it lets us scan ALL
norms in 10+ models in ~10 min.

Outputs:
  - results/e15_full_norm_curves.tsv  one row per (model, norm path)
  - results/e15_full_norm_curves.json full nested results for plotting
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import List, Tuple

import torch
from torch import Tensor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from e3_layernorm_dyt import per_channel_univariate_R2


DEVICE = torch.device("cpu")

CALIBRATION_TEXTS = [
    "The quick brown fox jumps over the lazy dog. " * 6,
    "Call me Ishmael. Some years ago, never mind how long precisely. " * 4,
    "It was the best of times, it was the worst of times. " * 4,
    "All happy families are alike; each unhappy family is unhappy in its own way. " * 4,
    "Mr and Mrs Dursley, of number four, Privet Drive, were proud to say "
    "that they were perfectly normal. " * 3,
    "In a hole in the ground there lived a hobbit. " * 4,
]


def load_model(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float32).to(DEVICE).eval()
    return model, tok


def find_norms(model):
    out = []
    for name, mod in model.named_modules():
        cls = type(mod).__name__
        if "LayerNorm" in cls or "RMSNorm" in cls or "RMSnorm" in cls:
            out.append((name, mod, cls))
    return out


def classify_norm_position(name: str) -> str:
    """Heuristic name-based classification of where in the block this norm sits."""
    low = name.lower()
    if "final" in low.rsplit(".", 1)[-1] and "decoder.final" in low:
        return "model_final"
    if low.endswith(".norm") or low.endswith(".ln_f") or low.endswith(".final_layer_norm"):
        return "model_final"
    if "input_layernorm" in low or "ln_1" in low or "self_attn_layer_norm" in low:
        return "pre_attn"
    if "post_attention_layernorm" in low or "ln_2" in low:
        return "pre_mlp"
    if "final_layer_norm" in low and "layers" in low:
        # OPT names: final_layer_norm inside a layer = post-attention pre-MLP norm.
        return "pre_mlp"
    return "other"


def layer_index_from_name(name: str) -> int:
    """Extract numeric layer index from a name like 'transformer.h.7.ln_1' → 7."""
    parts = name.split(".")
    for i, p in enumerate(parts):
        if p in ("h", "layers"):
            if i + 1 < len(parts):
                try:
                    return int(parts[i + 1])
                except ValueError:
                    return -1
    return -1


@torch.no_grad()
def capture_all_norms(model, tok, norms, token_limit: int = 1500):
    """Single forward pass capturing I/O of every norm at once."""
    captured = {name: {"in": [], "out": []} for name, _, _ in norms}

    handles = []
    for name, mod, _ in norms:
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
                if x_in.dim() >= 2:
                    x_in = x_in.reshape(-1, x_in.shape[-1])
                if out.dim() >= 2:
                    out = out.reshape(-1, out.shape[-1])
                captured[nm]["in"].append(x_in)
                captured[nm]["out"].append(out)
            return hook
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
            out[name] = (X, Y)
    return out


def compute_curve(model_name: str):
    print(f"\n=== {model_name} ===", flush=True)
    try:
        model, tok = load_model(model_name)
    except Exception as e:
        print(f"  FAILED to load: {e}")
        return None
    norms = find_norms(model)
    print(f"  loaded: {len(norms)} norms", flush=True)
    t0 = time.time()
    io = capture_all_norms(model, tok, norms, token_limit=1500)
    cap_t = time.time() - t0

    rows = []
    for name, mod, cls in norms:
        if name not in io:
            continue
        X, Y = io[name]
        if X.shape != Y.shape or X.shape[1] < 4 or X.shape[0] < 32:
            continue
        H = X.shape[1]
        r2 = per_channel_univariate_R2(X, Y)
        rows.append(dict(
            module=name,
            module_kind=cls,
            layer=layer_index_from_name(name),
            position=classify_norm_position(name),
            H=H,
            n_tokens=int(X.shape[0]),
            frac_r2_0_9=float((r2 > 0.9).float().mean().item()),
            frac_r2_0_5=float((r2 > 0.5).float().mean().item()),
            frac_r2_0_99=float((r2 > 0.99).float().mean().item()),
            mean_r2=float(r2.mean().item()),
            median_r2=float(r2.median().item()),
        ))
    print(f"  captured all {len(rows)} norms in {cap_t:.1f}s", flush=True)
    del model
    return dict(model=model_name, rows=rows)


def main():
    out_tsv = ROOT.parent / "results" / "e15_full_norm_curves.tsv"
    out_json = ROOT.parent / "results" / "e15_full_norm_curves.json"
    out_tsv.parent.mkdir(exist_ok=True)

    MODELS = [
        # GPT-2 sequential + LN, scale span
        "gpt2",
        "gpt2-medium",
        "distilgpt2",
        # OPT sequential + LN
        "facebook/opt-125m",
        "facebook/opt-350m",
        # Pythia parallel + LN, scale span
        "EleutherAI/pythia-70m",
        "EleutherAI/pythia-160m",
        "EleutherAI/pythia-410m",
        "EleutherAI/pythia-1b",
        # Llama-style sequential + RMSNorm
        "HuggingFaceTB/SmolLM-135M",
        "HuggingFaceTB/SmolLM-360M",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    ]

    rows = ["model\tmodule\tmodule_kind\tlayer\tposition\tH\tn_tokens\tfrac_r²>0.9\tfrac_r²>0.5\tfrac_r²>0.99\tmean_r²\tmedian_r²"]
    all_results = []
    for m in MODELS:
        try:
            r = compute_curve(m)
        except Exception as e:
            print(f"  {m}: crashed ({e})", flush=True)
            continue
        if r is None:
            continue
        all_results.append(r)
        for sub in r["rows"]:
            rows.append(
                f"{m}\t{sub['module']}\t{sub['module_kind']}\t{sub['layer']}\t{sub['position']}\t"
                f"{sub['H']}\t{sub['n_tokens']}\t{sub['frac_r2_0_9']:.3f}\t{sub['frac_r2_0_5']:.3f}\t"
                f"{sub['frac_r2_0_99']:.3f}\t{sub['mean_r2']:.3f}\t{sub['median_r2']:.3f}"
            )

    with open(out_tsv, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    with open(out_json, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nresults: {out_tsv}, {out_json}")


if __name__ == "__main__":
    main()
