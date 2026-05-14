"""E20: data-distribution robustness of the U-shape / inverted-curve.

Probe 4 representative models (1 GPT-2, 1 Pythia, 1 Mamba, 1 RWKV) on 3
calibration distributions:
  * prose (current default)
  * code (Python source snippets)
  * math (LaTeX-like math statements)

For each (model × distribution), compute the per-layer r²>0.9 curve.
If curves are stable across distributions → architectural property.
If curves vary → task/data-dependent property.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from e15_full_norm_curves import (
    load_model, find_norms, layer_index_from_name, classify_norm_position,
)
import e15_full_norm_curves as e15mod
from e3_layernorm_dyt import per_channel_univariate_R2


PROSE = [
    "The quick brown fox jumps over the lazy dog. " * 6,
    "Call me Ishmael. Some years ago, never mind how long precisely. " * 4,
    "It was the best of times, it was the worst of times. " * 4,
    "All happy families are alike; each unhappy family is unhappy in its own way. " * 4,
    "Mr and Mrs Dursley, of number four, Privet Drive. " * 3,
    "In a hole in the ground there lived a hobbit. " * 4,
]

CODE = [
    """def fibonacci(n):
    if n <= 1:
        return n
    a, b = 0, 1
    for _ in range(2, n + 1):
        a, b = b, a + b
    return b

class TreeNode:
    def __init__(self, value, left=None, right=None):
        self.value = value
        self.left = left
        self.right = right

    def insert(self, value):
        if value < self.value:
            if self.left is None:
                self.left = TreeNode(value)
            else:
                self.left.insert(value)
        else:
            if self.right is None:
                self.right = TreeNode(value)
            else:
                self.right.insert(value)
""" * 3,
    """import numpy as np
import torch

def softmax(x, axis=-1):
    x_max = x.max(axis=axis, keepdim=True)
    e_x = np.exp(x - x_max)
    return e_x / e_x.sum(axis=axis, keepdim=True)

def cross_entropy_loss(logits, labels):
    log_probs = torch.log_softmax(logits, dim=-1)
    return -log_probs.gather(1, labels.unsqueeze(1)).mean()

def train_step(model, batch, optimizer):
    optimizer.zero_grad()
    outputs = model(batch['input_ids'])
    loss = cross_entropy_loss(outputs.logits, batch['labels'])
    loss.backward()
    optimizer.step()
    return loss.item()
""" * 3,
    """// JavaScript event handler with async fetch
async function loadUserData(userId) {
    try {
        const response = await fetch(`/api/users/${userId}`);
        if (!response.ok) {
            throw new Error(`HTTP ${response.status}`);
        }
        const data = await response.json();
        return data;
    } catch (error) {
        console.error('Failed to load user:', error);
        return null;
    }
}

const button = document.querySelector('#load-button');
button.addEventListener('click', async () => {
    const userData = await loadUserData(42);
    if (userData) {
        document.getElementById('name').textContent = userData.name;
    }
});
""" * 3,
]

MATH = [
    r"""Theorem (Cauchy-Schwarz). For all u, v in R^n,
$$|\langle u, v \rangle| \leq \|u\| \cdot \|v\|$$
with equality iff u and v are linearly dependent.

Proof. If v = 0, the inequality is trivially satisfied.
Otherwise, define $t = \langle u, v \rangle / \langle v, v \rangle$.
Then $\|u - tv\|^2 \geq 0$ expands to
$\langle u, u \rangle - 2 t \langle u, v \rangle + t^2 \langle v, v \rangle \geq 0$,
which simplifies to $\|u\|^2 \|v\|^2 \geq \langle u, v \rangle^2$.
Taking square roots yields the claim. \square
""" * 2,
    r"""Definition. A topological space $(X, \tau)$ is compact if every open
cover has a finite subcover.

Theorem (Heine-Borel). A subset $K \subseteq \mathbb{R}^n$ is compact
if and only if $K$ is closed and bounded.

Proof sketch ($\Rightarrow$). Suppose $K$ is compact. We show $K$ is
bounded: the open cover $\{B(0, r) : r > 0\}$ has a finite subcover,
so $K \subseteq B(0, R)$ for some finite $R$. We show $K$ is closed:
if $x \notin K$, consider the open cover
$\{X \setminus \overline{B(x, 1/n)}\}$ of $K$; ...
""" * 2,
    r"""Lemma. For $a, b > 0$ and $p > 1$ with conjugate exponent $q$ such
that $1/p + 1/q = 1$, we have Young's inequality:
$$ab \leq \frac{a^p}{p} + \frac{b^q}{q}.$$
Proof. The function $f(x) = \log x$ is concave. By Jensen's inequality
applied to the convex combination $\frac{1}{p} \log(a^p) + \frac{1}{q}
\log(b^q)$, we obtain $\log(a b) \leq \log\left(\frac{a^p}{p} +
\frac{b^q}{q}\right)$. Exponentiating gives the claim.

Equality holds iff $a^p = b^q$, by the strict concavity of log.
""" * 2,
]

DISTRIBUTIONS = {"prose": PROSE, "code": CODE, "math": MATH}


@torch.no_grad()
def compute_curve(model, tok, norms, calibration_texts, token_limit=1500):
    e15mod.CALIBRATION_TEXTS = calibration_texts
    io = e15mod.capture_all_norms(model, tok, norms, token_limit=token_limit)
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
            layer=layer_index_from_name(name),
            position=classify_norm_position(name),
            H=H,
            frac_r2_0_9=float((r2 > 0.9).float().mean().item()),
        ))
    return rows


def main():
    out_json = ROOT.parent / "results" / "e20_data_robust.json"
    out_tsv = ROOT.parent / "results" / "e20_data_robust.tsv"
    out_tsv.parent.mkdir(exist_ok=True)

    MODELS = [
        "gpt2",
        "EleutherAI/pythia-160m",
        "state-spaces/mamba-130m-hf",
        "RWKV/rwkv-4-169m-pile",
    ]

    rows = ["model\tdistribution\tmodule\tlayer\tposition\tH\tfrac_r²>0.9"]
    all_results = []
    for m in MODELS:
        print(f"\n=== {m} ===", flush=True)
        try:
            model, tok = load_model(m)
        except Exception as e:
            print(f"  FAILED: {e}")
            continue
        norms = find_norms(model)
        print(f"  {len(norms)} norms", flush=True)
        for dist_name, texts in DISTRIBUTIONS.items():
            t0 = time.time()
            sub_rows = compute_curve(model, tok, norms, texts)
            print(f"  [{dist_name:>5s}] {len(sub_rows)} norms scanned in {time.time()-t0:.1f}s", flush=True)
            for r in sub_rows:
                rows.append(
                    f"{m}\t{dist_name}\t{r['module']}\t{r['layer']}\t{r['position']}\t"
                    f"{r['H']}\t{r['frac_r2_0_9']:.3f}"
                )
                all_results.append(dict(model=m, distribution=dist_name, **r))
        del model

    with open(out_tsv, "w") as fh:
        fh.write("\n".join(rows) + "\n")
    with open(out_json, "w") as fh:
        json.dump(all_results, fh, indent=2)
    print(f"\nresults: {out_tsv}, {out_json}")


if __name__ == "__main__":
    main()
