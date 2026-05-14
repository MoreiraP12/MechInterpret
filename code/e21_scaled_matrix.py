"""E21: scaled data × model matrix.

For each model in the broad scan, probe per-layer r²>0.9 on 6 calibration
distributions: prose, code, math, dialogue, instruction, multilingual.

Output: (model, distribution, layer) → r²>0.9 fraction.
Summarized: (model, distribution) → trough_depth (min over layers).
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


DISTRIBUTIONS = {
    "prose": [
        "The quick brown fox jumps over the lazy dog. " * 6,
        "Call me Ishmael. Some years ago, never mind how long precisely. " * 4,
        "It was the best of times, it was the worst of times. " * 4,
        "All happy families are alike; each unhappy family is unhappy in its own way. " * 4,
        "Mr and Mrs Dursley, of number four, Privet Drive. " * 3,
        "In a hole in the ground there lived a hobbit. " * 4,
    ],
    "code": [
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
""" * 4,
        """import numpy as np
def softmax(x, axis=-1):
    x_max = x.max(axis=axis, keepdims=True)
    return np.exp(x - x_max) / np.exp(x - x_max).sum(axis=axis, keepdims=True)

def relu(x):
    return np.maximum(0, x)

def cross_entropy(logits, labels):
    return -np.log_softmax(logits)[labels].mean()

class LinearLayer:
    def __init__(self, in_dim, out_dim):
        self.W = np.random.randn(in_dim, out_dim) * 0.01
        self.b = np.zeros(out_dim)
    def __call__(self, x):
        return x @ self.W + self.b
""" * 3,
        """// Async fetch with error handling
async function loadUser(id) {
    const r = await fetch(`/api/users/${id}`);
    if (!r.ok) throw new Error(`HTTP ${r.status}`);
    return r.json();
}
const btn = document.getElementById('go');
btn.addEventListener('click', async () => {
    const data = await loadUser(42);
    document.body.innerText = JSON.stringify(data);
});
""" * 4,
    ],
    "math": [
        r"""Theorem (Cauchy-Schwarz). For all u, v in R^n,
$|\langle u, v \rangle| \leq \|u\| \cdot \|v\|$ with equality iff
linearly dependent. Proof: If v=0, trivial. Else $t = \langle u, v\rangle/\langle v,v\rangle$,
then $\|u - tv\|^2 \geq 0$ yields the inequality. \square
""" * 3,
        r"""Definition. Compactness: every open cover admits a finite subcover.
Theorem (Heine-Borel). $K \subseteq \mathbb{R}^n$ compact iff closed and bounded.
Lemma (Young). For $a,b>0$ and $1/p+1/q=1$: $ab \leq a^p/p + b^q/q$.
Proof by Jensen's inequality applied to $\log$.
""" * 3,
        r"""Lemma. If $f: \mathbb{R}\to\mathbb{R}$ is differentiable at $x_0$, then $f$ is
continuous at $x_0$. Proof: $|f(x) - f(x_0)| = |x - x_0| \cdot
|f(x)-f(x_0)|/|x-x_0|$. As $x\to x_0$, RHS $\to 0 \cdot f'(x_0) = 0$.

Definition. Limit: $\lim_{x \to a} f(x) = L$ means
$\forall \varepsilon > 0\ \exists \delta > 0$ such that $0 < |x-a| < \delta \Rightarrow |f(x)-L|<\varepsilon$.
""" * 3,
    ],
    "dialogue": [
        """User: Hi, can you help me debug my Python script?
Assistant: Sure! What's the error you're seeing?
User: It says 'TypeError: unsupported operand type'.
Assistant: That usually means you're combining incompatible types. Can you share the line?
User: Yes, it's `result = "5" + 3`.
Assistant: Right — you can't add a string and an integer directly. You need either `int("5") + 3` or `"5" + str(3)`.
User: Oh I see, thanks!
Assistant: No problem. Anything else?
""" * 3,
        """Alice: Did you see the news today?
Bob: Which one? About the election?
Alice: No, the science one — they found a new exoplanet.
Bob: Really? Where?
Alice: About 100 light-years away. They think it might have water.
Bob: That's incredible. Maybe life?
Alice: Too soon to say, but interesting.
""" * 3,
        """Q: What's the difference between supervised and unsupervised learning?
A: Supervised uses labeled data; unsupervised finds patterns without labels.
Q: And reinforcement learning?
A: That's a third paradigm — an agent learns by interacting with an environment.
Q: Are these mutually exclusive?
A: No, in practice they're often combined — e.g., self-supervised pretraining followed by supervised fine-tuning.
""" * 3,
    ],
    "instruction": [
        """Instruction: Summarize the following paragraph in one sentence.
Input: Recent research has shown that transformers exhibit emergent capabilities at scale,
including in-context learning, chain-of-thought reasoning, and tool use.
Output: Transformers gain new abilities like reasoning and tool use as they scale.

Instruction: Translate to French.
Input: The weather is beautiful today.
Output: Le temps est magnifique aujourd'hui.

Instruction: List three benefits of exercise.
Output: 1. Improves cardiovascular health. 2. Boosts mood and reduces anxiety. 3. Helps maintain healthy weight.
""" * 3,
        """### Instruction
Write a haiku about a cat.

### Response
Whiskers in the dawn,
Silent paws on wooden floor —
The hunter awakes.

### Instruction
Explain photosynthesis to a child.

### Response
Plants are like little chefs! They use sunlight as their kitchen, water from their roots, and air from their leaves to cook food for themselves. They give us oxygen as a thank-you gift.
""" * 3,
    ],
    "multilingual": [
        """English: Good morning, how are you?
French: Bonjour, comment allez-vous?
Spanish: Buenos días, ¿cómo estás?
German: Guten Morgen, wie geht es Ihnen?
Italian: Buongiorno, come sta?
Portuguese: Bom dia, como vai você?
Japanese: おはようございます、お元気ですか？
Chinese: 早上好，你好吗？
""" * 3,
        """La vie est belle. La vida es hermosa. Das Leben ist schön. La vita è bella.
A vida é bela. ⽣活很美好。人生は美しい。 الحياة جميلة. जीवन सुंदर है।
Жизнь прекрасна. Život je krásný. Życie jest piękne. הצָבעים יפים.
""" * 4,
    ],
}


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
        r2 = per_channel_univariate_R2(X, Y)
        rows.append(dict(
            module=name,
            layer=layer_index_from_name(name),
            position=classify_norm_position(name),
            H=X.shape[1],
            n_tokens=int(X.shape[0]),
            frac_r2_0_9=float((r2 > 0.9).float().mean().item()),
        ))
    return rows


def main():
    out_tsv = ROOT.parent / "results" / "e21_scaled_matrix.tsv"
    out_json = ROOT.parent / "results" / "e21_scaled_matrix.json"
    out_tsv.parent.mkdir(exist_ok=True)

    MODELS = [
        # attention transformers, sequential
        "gpt2",
        "distilgpt2",
        "facebook/opt-125m",
        "facebook/opt-350m",
        "bigscience/bloom-560m",
        # attention transformers, parallel
        "EleutherAI/pythia-70m",
        "EleutherAI/pythia-160m",
        "EleutherAI/pythia-410m",
        "EleutherAI/pythia-1b",
        "microsoft/phi-1_5",
        # llama-style sequential RMSNorm
        "HuggingFaceTB/SmolLM-135M",
        "HuggingFaceTB/SmolLM2-135M",
        "Qwen/Qwen2.5-0.5B",
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "allenai/OLMo-1B-hf",
        # non-attention
        "state-spaces/mamba-130m-hf",
        "RWKV/rwkv-4-169m-pile",
        "RWKV/rwkv-4-430m-pile",
    ]

    rows = ["model\tdistribution\tmodule\tlayer\tposition\tH\tfrac_r²>0.9"]
    all_results = []
    for m in MODELS:
        print(f"\n=== {m} ===", flush=True)
        try:
            model, tok = load_model(m)
        except Exception as e:
            print(f"  FAILED to load: {e}", flush=True)
            continue
        norms = find_norms(model)
        print(f"  {len(norms)} norms", flush=True)
        for dist_name, texts in DISTRIBUTIONS.items():
            t0 = time.time()
            try:
                sub_rows = compute_curve(model, tok, norms, texts)
                print(f"  [{dist_name:>12s}] {len(sub_rows)} norms in {time.time()-t0:.1f}s", flush=True)
            except Exception as e:
                print(f"  [{dist_name:>12s}] FAILED: {e}", flush=True)
                continue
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
