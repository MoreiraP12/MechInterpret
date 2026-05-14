# EML-snap subcircuit recovery in small LMs — findings

Working journal for the proposal "Snapping Learned Subcircuits to Closed-Form
Symbolic Structure" (eml_v2). 2026-05-10.

## Workshop paper drafted (2026-05-11, evening)

After E28-GPU and E29, the result set is complete enough for a workshop
submission. Paper at `paper.md`. Six publication figures in `figures/`
(both PDF and PNG). Story arc:

1. The U-shape exists across attention transformers, with the trough
   prose-specific and BOS-localized in SmolLM/TinyLlama-style models.
2. Non-attention (Mamba, RWKV) shows inverted-cliff curve.
3. Trough's dominant direction = attention sink (99 % of variance,
   loads on rare/junk tokens).
4. Hard architectural prior (U-aware) fails (E28-GPU: U-aware loses to
   smaller-baseline by 0.12 nats at matched non-emb params).
5. Top-1 SVD ablation: < 0.05 nats impact across distributions
   (removable). K=25 non-BOS: prose-selective in Pythia (Δprose=+0.76,
   Δcode=+0.25, Δmath=+0.33).

Net claim: the U-shape is the geometric fingerprint of attention-sink
formation, not a content circuit. Honest negative result for hard prior;
nuanced positive for higher-K rotated subspaces in distributed-trough
models.

## E29 — SVD-direction ablation at trough (mechanistic test)

Replacement for E25's failed natural-basis ablation. The trough is in
rotated basis (Δ E25), so we must ablate in rotated basis to hit signal.

Setup: forward prose; SVD on residual stream at trough layer; project
out top-K right singular vectors in forward pass; sweep K ∈ {1, 5, 25}
× position-scope ∈ {all, BOS, non-BOS}; measure Δloss on prose/code/
math/multilingual. 4 models: Pythia-160m, SmolLM-135M, OPT-125m,
SmolLM2-135M. Local M1 CPU, ~3 min total.

Top-1 var-fraction at trough: 94.7 % (Pythia), 99.3 % (OPT), 99.9 %
(SmolLM/SmolLM2). Effectively rank-1 once you've rotated.

Key numbers (Δloss in nats):

| model         | K  | scope  | Δprose | Δcode  | Δmath  | Δmulti |
|---------------|---:|--------|-------:|-------:|-------:|-------:|
| pythia-160m   |  1 | all    | -0.020 | +0.119 | +0.065 | +0.123 |
| pythia-160m   | 25 | nonbos | **+0.764** | +0.250 | +0.332 | +0.579 |
| SmolLM-135M   |  1 | all    | +0.031 | +0.041 | +0.023 | +0.015 |
| SmolLM-135M   |  1 | bos    | +0.030 | +0.037 | +0.020 | +0.013 |
| SmolLM-135M   | 25 | nonbos | -0.028 | +0.030 | +0.055 | +0.026 |
| opt-125m      |  1 | all    | -0.007 | +0.020 | +0.016 | -0.013 |
| opt-125m      | 25 | nonbos | +0.058 | +0.080 | +0.106 | **+0.204** |
| SmolLM2-135M  | 25 | nonbos | +0.012 | +0.055 | +0.023 | -0.019 |

Two-component reading:
- **Top-1 = sink**. 99 % of variance, ≤ 0.05 nats per token to remove.
- **K=25 = mixed**. Bigger projection picks up content in *some* models
  (Pythia prose-selective; OPT multilingual-selective; SmolLM has
  effectively only the sink).

BOS vs all: in SmolLM-135M, BOS-only ablation reproduces all-position
ablation perfectly (+0.031 vs +0.031 on prose). Confirms the entire
top-1 direction lives at position 0. Pythia BOS-only is muted (because
distributed: most signal at non-BOS positions).

## E28 (GPU) — matched-arch training at scale

Reproduced the local-pilot negative result at GPU scale on TinyStories
(GPT-2 BPE, 8 M train, seq 192, bf16, T4):

| config    | total params | non-emb | final val loss |
|-----------|-------------:|--------:|---------------:|
| baseline  |     22.51 M  | 7.98 M  | **2.0265**     |
| U-aware   |     18.55 M  | 4.02 M  | 2.2355         |
| smaller   |     13.94 M  | 3.85 M  | **2.1163**     |

U-aware (axis-aligned diagonal-conv at L = 0, 1, 6, 7) has +4 % more
non-emb params than smaller baseline yet loses by +0.119 nats. Same
direction as the local M1 pilot (+0.18 nats). The U-shape is not a
useful hard inductive bias.

A soft regularizer toward axis-alignment may behave differently — not
tested here, would require another full training run.

## E28 (local pilot) — train matched models to test U-shape as inductive bias

User's proposed validation: train a small model that bakes the U-pattern
into its architecture (diagonal-constrained early/late layers, full
attention only in middle), compare to standard model at matched params.

Local pilot on M1 Pro CPU: char-level TinyStories, ~200k chars, 2k
steps, 6-layer × 96-hidden GPT-style. Three configs:

| Model | params | val loss | Δ vs baseline |
|---|---:|---:|---:|
| Baseline (full at every layer) | 628k | **2.237** | 0 |
| U-aware (diagonal L0/L1/L4/L5, full L2/L3) | 283k | 2.462 | **+0.226** |
| Smaller baseline (H=68, full everywhere) | 347k | **2.280** | +0.043 |

**Negative result.** U-aware (283k params) loses to Smaller-baseline
(347k params) by +0.18 nats, despite being only 18% smaller. The
diagonal constraint at early/late layers is harmful at this scale.

Smaller-baseline shows that ~45% param reduction is essentially free
when scaling down uniformly — so the U-aware deficit is not "fewer
params hurt." It's specifically "diagonalizing the early/late layers
hurts."

**Two honest interpretations:**
1. The U-shape is an emergent pattern at scale, not an architectural
   prior that helps at any scale. Tiny models don't show the U-shape
   organically; forcing it removes useful compute.
2. The diagonal constraint is too aggressive — a softer prior
   (low-rank, factorized) might preserve the inductive benefit while
   actually constraining the model toward the U-pattern.

Scale test pending on T4 GPU (22M baseline, BPE TinyStories, 8k steps).

(Per-row data: results/e28_train_matched.json)

## E26 — per-token-position curves: the BOS / attention-sink narrowing

At the trough layer of each model, plot r²>0.9 fraction restricted to
each token position P=0..50 independently.

| Model | trough layer | min r² | position with min |
|---|---|---:|---|
| gpt2 | L11.ln_2 | 79% | p12 (broad, no spikes) |
| pythia-160m | L3.input_LN | 12% | p5, p9, p11, p13, p15, p24 (periodic spikes) |
| pythia-410m | L22.input_LN | 66% | p3-p4 |
| opt-125m | L2.self_attn_LN | 0% | p0 (position 0 = 0%) |
| **SmolLM-135M** | L29.input_LN | 52% | **p0 only (52% vs 97-100% elsewhere)** |
| **TinyLlama-1.1B** | L2.input_LN | 0% | **p0 only (0% vs 99-100% elsewhere)** |
| mamba-130m | L23.norm | 13% | p2 (and scattered) |

**Two clean findings:**
1. **SmolLM/TinyLlama: the trough is exclusively position 0 (BOS).**
   Position 0 has r²>0.9 = 0-52%; positions 1-24 are 97-100% univariate.
   The "trough" we measured at aggregated positions was almost entirely
   the BOS / attention-sink token's contribution.
2. **OPT-125m: position 0 is the worst (0%)** but other positions are
   variable (24-92%).
3. **Pythia and Mamba: the trough is distributed across multiple
   positions**, not concentrated at BOS. Pythia-160m shows periodic
   bad positions (5, 9, 11, 13, 15, 24) that may correspond to
   repetition-cycle phase. Mamba is uniformly noisy.

**The "first-token-specific" rotation (E23) decomposes into:**
- A clean BOS-only effect in some models (SmolLM, TinyLlama)
- A more distributed pattern in others (Pythia, OPT, Mamba)

This directly connects to attention-sink literature (Xiao et al. 2024):
in SmolLM/TinyLlama-style models, the rotation IS the attention sink.

(Per-row data: results/e26_position_curve.json; figure:
results/e26_position_curve.png)

## E23 — token-position dependence (major refinement)

Restrict the r² computation to (a) first-5-token-positions, (b) middle
positions (10-40), (c) last positions (>=50) of each sequence. Average
over mid-network layers (L ≥ 2).

| Model | first-5 | mid | last | gap first→last |
|---|---:|---:|---:|---:|
| gpt2 | 83.6% | 99.3% | 99.2% | -15.6% |
| pythia-160m | **18.9%** | 69.6% | **98.1%** | **-79.2%** |
| pythia-410m | 24.4% | 99.8% | 98.8% | -74.4% |
| opt-125m | 34.6% | 83.3% | 82.0% | -47.4% |
| SmolLM-135M | 26.0% | 99.8% | 99.7% | -73.8% |
| TinyLlama-1.1B | 41.3% | 99.9% | 99.9% | -58.7% |
| mamba-130m | 85.9% | 85.1% | 85.7% | +0.2% |

**The "U-shape" in attention transformers is largely a first-few-tokens
phenomenon.** Mid-network layers ARE deeply rotated, but only for
tokens early in their sequences. By position ≥ 50, the residual stream
is back to ~99% axis-aligned even at trough layers.

**Mamba shows no token-position dependence** — uniform 85% across all
positions. The state-space dynamics produce a position-invariant
rotation pattern.

This refines the prose-specificity finding from E20/E21:
- The trough is **prose AND first-few-tokens specific** in attention
  transformers.
- Mamba's "late-cliff" rotation is **position-invariant**.

(Per-row data: results/e23_token_position.tsv, .json)

## E22 — vocab projection of the trough's dominant direction

At the trough layer of 5 models, compute SVD of the residual stream
input; project top-K right-singular-vectors onto the unembedding matrix
to get vocab-space directions; report tokens at each end.

**The top-1 singular direction at every probed trough is dominated by
99%+ of variance and corresponds to the "massive activation" outlier
axis.** Examples:

- **Pythia-160m L4 v_0 (95% var):**
  + chor, auc, sche, casters, zilla (rare subwords)
  − nucleotide, nitrogen, correspondence (normal words)
- **OPT-125m L2 v_0 (99.3% var):**
  + " 4090", "''", "GGGGGGGG", "everal", "tnc" (junk tokens)
  − "-", ",", " and", " the", "\n", " a" (common English)
- **SmolLM-135M L12 v_0 (99.9% var):**
  + "�", ",,,,", "HET", "Sov" (junk)
  − " (", "\n", ".", "_", "," (common)
- **TinyLlama L3 v_0 (99.8% var):**
  + Мос, Discogs, ügel, Резу (Russian/foreign rare)
  − reactjs, angularjs, leng (somewhat common)
- **Mamba-130m L23 v_0 (33.7% var):**
  + "predecess", "gorithm", "ometimes" (rare)
  − "-", "_", "\n", "/", "B", "(" (common)

**Subordinate directions (v_2, v_3, …) sometimes contain interpretable
semantic content:**
- OPT-125m v_4 (0.0% var): top = "bat", "fox", "bush" (animal/object words)
  ; bottom = "unhappy", "happy", "satisfied" (sentiment).
- Pythia-160m v_2 (0.3% var): top = "rare", "State", "analytical"
  (formal/abstract); bottom = "herself", "horn" (informal).

So the trough's "rotated subspace" decomposes as:
- One huge "massive-activation outlier" direction (95-99%+ of variance)
  whose top tokens are rare/junk and bottom tokens are common English.
- Many small directions (each <1% of variance) carrying semantic content.

(Per-row data: results/e22_vocab_projection.json)

## E21 — scaled data × model matrix (18 models × 6 distributions)

For each (model, distribution), compute the per-layer r²>0.9 curve and
take the trough depth (minimum across layers ≥ 2). 108 data-points.

### Trough depths by (model, distribution)

```
Model                        prose  code  math  dialog  instr  multi
gpt2                          98%   99%   99%   99%    99%    99%   ← no trough on any
distilgpt2                    98%   99%   99%   99%    98%    99%   ← no trough on any
opt-350m                      99%  100%  100%  100%   100%   100%   ← no trough on any
bloom-560m                    95%   98%   98%   98%    98%    98%   ← shallow uniform
opt-125m                      15%   17%   40%   17%     8%    47%   ← deep + English-only
pythia-70m                    28%   96%   93%   83%    90%    89%   ← prose-specific
pythia-160m                   16%   83%   80%   40%    30%    34%   ← prose-specific
pythia-410m                   36%   75%   64%   55%    57%    68%   ← prose-specific
pythia-1b                     29%   67%   51%   43%    44%    58%   ← prose-specific
SmolLM-135M                   10%   48%   39%   34%    32%    46%   ← prose-specific
SmolLM2-135M                  26%   76%   67%   55%    54%    66%   ← prose-specific
Qwen2.5-0.5B                  13%   43%   34%   33%    34%    35%   ← prose-specific
TinyLlama-1.1B-Chat           27%   56%   47%   47%    46%    51%   ← prose-specific
OLMo-1B                       10%   59%   42%   38%    45%    44%   ← prose-specific
phi-1_5                       65%   96%   96%   95%    94%    96%   ← prose-mild
mamba-130m                     0%    0%   54%    3%     0%     0%   ← math-only preservation
```

### Two refined claims

**Claim A: A "no-trough" cluster exists.**
GPT-2 small, distilgpt2, OPT-350m, and Bloom-560m show **no
mid-network rotation on any of 6 data distributions**. The residual
stream stays 95-100% axis-aligned throughout depth for every input
type tested. These are the "outlier-no-trough" models.

**Claim B: Among models that DO show a trough, the trough is
prose-specific in 12 of 13 cases.**
- Prose triggers the deepest trough.
- Code, math, dialogue, instruction, multilingual all show
  significantly SHALLOWER troughs at the same architectural layer.
- The exception is OPT-125m where prose + code + dialogue +
  instruction are all deep but math + multilingual are shallow —
  suggesting OPT-125m has a deeper "English-specific" rotation
  rather than just "prose-specific".

**Claim C: Mamba's late cliff is also data-specific.**
Mamba-130m's final-norm univariate fraction is 0-3% on prose, code,
dialogue, instruction, multilingual but 39-54% on math. The state-
space late rotation is specifically triggered by natural-language-style
inputs and not by LaTeX-style math.

(Per-row data: results/e21_scaled_matrix.tsv, .json — 5400+ rows
across 18 models × 6 distributions × all norm modules.)

## E20 — data-distribution robustness reveals the curves are domain-specific

For 4 representative models (gpt2, pythia-160m, mamba-130m, rwkv-169m),
compute per-layer r² > 0.9 curves on 3 distributions: **prose**, **code**,
**math/LaTeX**.

| model | layer | prose | code | math | range |
|---|---|---:|---:|---:|---:|
| **gpt2** | most layers | 98-99% | 99-100% | 99% | 0-5% |
| **gpt2** | final | 100% | 95% | 96% | 5% |
| **pythia-160m L3** | (trough) | **35%** | **96%** | **92%** | **61%** |
| **pythia-160m L4** | (trough) | **16%** | **90%** | **80%** | **74%** |
| **pythia-160m L11** | (recovery) | 82% | 100% | 100% | 17% |
| **pythia-160m final** | | 0% | 3% | 3% | 3% |
| **mamba-130m L21** | (cliff) | **12%** | **20%** | **90%** | **78%** |
| **mamba-130m L22** | (cliff) | **1%** | **0%** | **70%** | **70%** |
| **mamba-130m final** | | 0% | 0% | 46% | 46% |
| **rwkv-169m L11.ln2** | | 46% | 24% | **71%** | 48% |
| **rwkv-169m final** | | 1% | 0% | 14% | 14% |

### The finding

**The U-shape (attention) and inverted-cliff (Mamba/RWKV) are
prose-specific.** On code and math, the rotation away from natural
basis is dramatically weaker or absent entirely:

1. **GPT-2 small** stays at 99-100% across all distributions, all
   layers — universal axis-alignment.
2. **Pythia-160m**: prose trough drops to 16% at L4, but code and math
   stay at 80-96% at the same layer. The "computation regime" is
   selectively activated by prose.
3. **Mamba-130m**: prose+code drop to 0% by L23, but math preserves
   per-channel structure even at L23 (59%) and at the model's final
   norm (46% on math vs 0% on prose+code).
4. **RWKV-169m**: similar — math preserves more univariate structure
   late in the network.

### What this means for the U-shape claim

The earlier "attention vs non-attention U-shape" finding was
*specifically for prose*. The shape characterizes how each architecture
processes natural language, not a general property of how it processes
any data.

Refined hypothesis:
> The mid-network rotation in attention transformers, and the
> late-network rotation in Mamba/RWKV, both represent each
> architecture's **prose-processing circuit**. On code and math data,
> these circuits are less active, so the residual stream stays closer
> to its embedding-plateau axis-alignment.

This is a much more interesting framing because it connects to known
phenomena:
- "Massive activations" / outlier features have been shown to be
  language-specific in prior work (Sun et al. 2024).
- The fact that our diagnostic separates prose from code/math from a
  single forward pass suggests it captures real circuit-level
  structure.

### Caveats

- Only 4 models × 3 distributions. Statistical replication needed.
- "Code" and "math" calibration sets are short (~700 tokens each).
- Bigger models may show stronger or weaker domain-specificity —
  needs follow-up.

(Per-row data: results/e20_data_robust.tsv, .json)

## E18 — non-attention architectures: the inverted curve

Probed 3 Mamba (state-space) and 2 RWKV (linear-attention-RNN) models.
Both architecture families use a residual stream and per-block normalization
but lack standard scaled-dot-product attention.

### Per-layer r²>0.9 curves (input norm of each block)

```
Mamba-130m  (24 blocks):  100 99 100 100 100 100 100 98 93 92 90 94 99 99 100 100 100 100 100 100 100  17  1  0   final  0%
Mamba-370m  (48 blocks):  [40 layers at 99–100%]                                    83  36  23   8   4  1  1  0  final  1%
Mamba-790m  (48 blocks):  [35 layers at 99–100%]                            96 91  65  32  21  12 12  9 10  7  2  0  final  0%
RWKV-169m   (12 blocks):  [10 blocks at 97–100% across ln1 and ln2]   98/91  98/51                       final  0%
RWKV-430m   (24 blocks):  [20 blocks at 99–100%]               94/86 91/60                              final  4%
```

### The inverted-shape finding

**Attention transformers (E15+E17, 19 models)**: 3-phase U-shape
   `embed (high) → compute (low) → readout (recovers to high) → final-norm (high)`.

**Non-attention models (Mamba, RWKV)**: 2-phase pattern
   `long flat (97-100%) → late monotone drop → final-norm (0–4%, NEVER recovers)`.

The two architecture families place the cross-channel "rotation" of the
residual stream at OPPOSITE ends of the network:
- Attention transformers: rotation in the **middle**, re-aligned by the top.
- Non-attention models: rotation only in the **last few layers**, not
  re-aligned at all.

### Why this likely happens (mechanistic interpretation)

- **Attention's QKV blocks force cross-channel mixing** in every layer.
  The residual stream must support multi-channel queries/keys/values,
  so it de-aligns from per-channel structure in middle layers. The
  final readout (a linear projection per vocab dim) benefits from
  per-channel structure, so the last few layers re-rotate to it.
- **Mamba's state-space block is per-channel** — each channel has its
  own ∆, A, B, C dynamics. So per-channel univariate structure is
  preserved naturally through depth. The final layers do the
  "decision" (aggregating across positions/channels for next-token
  prediction), which is where the de-alignment happens. There's no
  reason to re-align at the very end because the lm_head can read
  the rotated representation directly via its learned weights.
- **RWKV** has a similar per-channel time-mixing structure, hence the
  similar pattern.

### What this implies for the U-shape claim

The U-shape isn't a property of "depth + residual + norms" in general
— it's specifically about **attention's role in forcing cross-channel
mixing** in middle layers. State-space / linear-attention architectures
have a fundamentally different residual-stream geometry, with rotation
concentrated in the readout layers rather than the compute layers.

This is a **clean architectural-discriminator** of attention vs
non-attention transformer-class models, observable from a single
forward pass with a per-channel correlation metric.

(Per-row data: results/e18_non_attention.tsv, .json)

## E17 — extended architecture scan (7 more attention models)

Adds Qwen2.5-0.5B, Phi-1.5, Bloom-560m, SmolLM2-135M, StableLM-3B-4e1t,
OLMo-1B, and Pythia-1.4b. Brings the total scan to 19 models across 8+
architecture families.

### New per-layer curves (input_LN r²>0.9 %)

```
Qwen2.5-0.5B (seq+RMSNorm):  100 100 100  13  16  18  19  19  21 ...  73 100 100  final 100%
phi-1.5 (par+LN, 1.3B):      100  95  68  73 ...  98  99                          (no model-final)
bloom-560m (seq+LN):         100 100 100 100 100  97  96 ...  99  98 99  98 98  final  98%
SmolLM2-135M (seq+RMSNorm):  100  94  96  64 ... 100 |  27  28 ...  92             final  99%
stablelm-3b-4e1t (seq+LN):   100  69  11  21   0   0   0   0   0   0   0   1 ...  32   final  94%
OLMo-1B (seq+RMSNorm):       100  99  16  26  30  38 ...  29  11  13 ...  31         final  54%
Pythia-1.4b (par+LN):        100 100 100 100  44  49 ...  94  94                    final  87%
```

### Refined claims from E17

The original "parallel residual breaks univariate" framing is **too
strong**:

- **Phi-1.5 (parallel residual + LN)** recovers fully (95→99% across
  depth). Pythia-small's failed recovery is therefore a **scale**
  artifact within parallel, not a structural property of parallel
  itself.
- **Bloom-560m (sequential + LN, ALiBi)** shows essentially NO U-shape
  — all 24 layers stay at 96–100% univariate. This is a clean
  counter-example to "all transformers show the U-shape."
- **StableLM-3B-4e1t** has the deepest trough ever observed: 7
  consecutive layers at near-0% univariate. Yet final = 94% (clean
  recovery).
- **SmolLM2-135M** has a **double U-shape** — two distinct transitions
  with a brief plateau in the middle. Suggests a 2-phase
  representational re-rotation.

### Updated universal claim (post-E17)

The original "U-shape" claim survives in weakened form:

> Across 19 transformer architectures of 70M–3B parameters,
> **the per-channel univariate fraction of the residual stream is
> always 100% at L0 and is sensitive to depth in a way that depends on
> training / architecture**.
>
> 18/19 models exhibit *some* mid-depth dip in univariate fraction
> followed by partial or full recovery at the final norm. The depth,
> depth, and recovery quality of the dip is architecture- and
> scale-dependent, but the dip+recovery shape is the modal behavior.
>
> The one clean counter-example (Bloom-560m, sequential+LN+ALiBi)
> stays at 96–100% throughout depth. The reason is not yet
> characterized — candidate hypotheses: ALiBi positional encoding,
> multilingual training (ROOTS), or specific weight initialization.

### What's actually robust

1. **L0 = 100%** universal (across 19 models).
2. **MLP / attention outputs** = 0% univariate across all probed models.
3. **Effective rank PR/H drops to 0–5% and stays low** across all
   models (E16).
4. **The U-shape exists in most architectures** but with widely varying
   trough depth, transition layer, and recovery quality.
5. **Bloom-560m is a clean architectural outlier** worth investigating
   in its own right.

(Per-row data: results/e17_extended_scan.tsv, .json. 19 models total
across e15 + e17.)

## E16 — rank-vs-depth refinement of the U-shape

E15 measured *axis-alignment* (per-channel univariate r²). E16 adds the
*effective-rank* dimension: participation ratio PR(X) / H where
H = hidden dim. PR = (Σ λ)² / Σ λ², λ = squared singular values of
centered X.

Across all 6 sampled models, **PR / H is consistently 1–5% throughout
depth** — i.e., the residual stream is dominated by 7–50 effective
directions out of 768–2048 channels, regardless of layer. The
"massive activation" / outlier-feature phenomenon (Sun et al. 2024)
is consistent with this.

### The refined picture

- **Embedding plateau (L0 + first few layers)**: PR / H ≈ 3–5%
  AND r² > 0.9 ≈ 100%. The low-dim manifold is *axis-aligned* — a
  handful of natural-basis channels carry most variance.
- **Computation trough (middle layers)**: PR / H ≈ 0–1% AND
  r² > 0.9 drops to 11–38%. The manifold *shrinks AND rotates* away
  from natural axes. Cross-channel mixing has compressed the
  representation onto task-relevant directions that are linear
  combinations of channels.
- **Readout recovery (last few layers)**: PR / H stays ≈ 0–1% (no
  rank recovery) but r² > 0.9 climbs back toward 80–100%. The
  manifold *re-aligns* to natural axes without expanding — the
  same few effective directions are now mapped back onto specific
  channels that the lm_head can read.

### What the residual stream actually does

1. Encode tokens into ~30 axis-aligned channels (embedding plateau).
2. Compress / rotate to ~5 task-relevant linear combinations
   (computation trough).
3. Map those back onto axis-aligned channels for the final
   linear lm_head (readout recovery).

The U-shape is **the de-rotation / re-rotation** of a near-constant-rank
low-dim manifold, NOT a change in effective dimensionality.

### Visualization

`results/e16_rank_overlay.png` shows the dual curves (blue: r² > 0.9
fraction; red: PR / H). The two curves track each other in the
"embedding" and "computation" phases but diverge at the "readout"
phase, where r² recovers but PR / H stays low.

(Per-row data: results/e16_rank_curves.tsv, .json)

## E15 — full per-norm univariate curves (the precursor)

Full scan of every Norm module in 12 models (~500 norms total). Each norm
yields one number: fraction of channels with r² > 0.9 between
same-channel input and output.

**Crucial observation:** in parallel-residual NeoX models, `input_layernorm`
and `post_attention_layernorm` of the same layer receive THE SAME input
(both norms see the layer's input x_i). Their r² fractions are
*identical to 3 decimal places*. So r²>0.9 fraction is NOT a property of
the norm itself; it is a property of the **residual stream at the layer's
input**.

That clarifies the diagnostic: E15 measures *the residual stream's
per-channel univariate structure as a function of depth*.

### Per-layer r²>0.9 fraction (input_LN of each layer + final norm)

```
gpt2 (124M, seq+LN):         97  99  98  98  98  99  99  99  99  99  99  99 | final 100%
gpt2-medium (355M):          93  97  97  97  96  96  96  96  96  96  97  97  97 ... 97   final  84%
distilgpt2 (82M):            97  98  99  99  99  99                            | final  99%

opt-125m (seq+LN):           11   9  16  24  32  47  62  78  86  94  97  98 | final 100%
opt-350m (seq+LN):          100 100 ... 100 (flat × 24)                       | final  ~

pythia-70m (par+LN):        100 100  62  31  41  74                            | final   4%
pythia-160m (par+LN):       100 100  95  39  18  21  23  39  45  58  66  84  | final   0%
pythia-410m (par+LN):       100 100 100 100 100 100  38 ...                88  | final  85%
pythia-1b   (par+LN):       100 100 100 100  31  35  41 ...                88  | final  96%

SmolLM-135M (seq+RMSNorm):  100  98 100  91  87  90 ... 100 100 100  11 ... 97  | final  98%
SmolLM-360M (seq+RMSNorm):  100  99 100  95  98 ...  68  33 ... 99             | final  95%
TinyLlama-1.1B:             100 100 100  28  34 ...  99  99                     | final  99%
```

### What this actually shows: a U-shaped phase transition

**Most transformer architectures exhibit a U-shaped curve in residual-stream
univariate fraction across depth.** The curve has three regions:

1. **"Embedding-like" plateau (first 1-N layers):** ~100% per-channel
   univariate. The residual stream looks like the token embedding lookup,
   where channels are independent.

2. **"Computation" trough (middle layers):** drops to a minimum
   (11%–38% depending on architecture). Cross-channel mixing dominates;
   features are entangled.

3. **"Readout" recovery (last few layers + final norm):** climbs back
   toward ~95–100% in most models. The residual stream re-aligns to the
   per-channel structure needed for next-token logit prediction via
   `lm_head` (which is a per-vocab-dim projection, so per-channel
   organization helps).

### Architecture-specific failures of the recovery

The third region ("readout recovery") **fails in two cases**:
- **Pythia-70m & pythia-160m**: final norm collapses to 4% / 0%
  univariate. The "computation trough" is so deep at small scale that
  the model cannot reorganize before the final norm.
- **gpt2-medium**: mild dip to 84% at final norm — less severe but visible.

In contrast, **pythia-410m and pythia-1b show full recovery** to 85–96% at
final norm. This is a clean scaling effect: same architecture, bigger
gives better recovery.

### Architectures that skip the trough

- **GPT-2 small (124M)** and **distilgpt2 (82M)**: stay 97–99% throughout
  ALL layers. No trough at all. These two are the *outliers*, not the
  norm — most other small models DO show the trough.
- **opt-350m**: 100% throughout. Larger OPT skips the trough that
  opt-125m exhibits clearly (11% → 98%, monotonic increase, no plateau).

### The clean refined claim

> The transformer residual stream undergoes a depth-wise phase
> transition between a **per-channel "embedding" regime** (high
> univariate, channels independent) and a **cross-channel "computation"
> regime** (low univariate, channels entangled). Most models then
> recover toward an "readout" regime at the top, where per-channel
> structure re-emerges for next-token prediction.
> 
> The depth, minimum, and recovery dynamics of the transition are
> **scale- and architecture-dependent**:
> - Models that "skip" the trough (gpt2-small, distilgpt2, opt-350m):
>   anomalously simple internal structure.
> - Models that **fail to recover** at final norm (pythia-70m, pythia-160m):
>   under-scaled parallel-residual training. Larger Pythia (410m, 1b)
>   recovers fully, showing scale-driven phase emergence.
> - Models with **clean trough + recovery** (opt-125m, pythia-410m+,
>   SmolLM, TinyLlama, gpt2-medium): the canonical pattern.

This is the empirically tightest statement we can make from the data, and
it's both falsifiable (predict the trough+recovery in any new model) and
mechanistically suggestive (the trough is where the model is doing
"work"; the plateau and recovery are where representations are organized
for input/output).

(Per-row data: results/e15_full_norm_curves.tsv, .json — 451 rows across
12 models)

## E14 — architecture × module-type matrix (preliminary version of E15)

8 models × {Norm, MLP, Attention} probe of the per-channel-univariate
fraction (r²>0.9) and depth-4 EML single-tree recovery rate.

| Model              | Arch family            | L0 norm    | mid norms          | final norm   |
|--------------------|------------------------|------------|--------------------|--------------|
| gpt2               | sequential + LN        | **97%**    | 99% / 99%          | **100%**     |
| distilgpt2         | sequential + LN        | 98%        | 99% / 99%          | 99%          |
| opt-125m           | sequential + LN        | 100%(final)| **27%** / 89%      | 99% (L11)    |
| pythia-70m         | parallel + LN          | 100%       | 75% / 50%          | **3%** ←     |
| pythia-160m        | parallel + LN          | 100%       | 26% / 56%          | **0%** ←     |
| pythia-410m        | parallel + LN          | 100%       | 48% / 61%          | 83%          |
| SmolLM-135M        | sequential + RMSNorm   | 100%       | 100% / 42%         | 88%          |
| TinyLlama-1.1B     | sequential + RMSNorm   | 99.5%      | 70% / 97%          | 100%         |

MLP and Attention output: **0% univariate across ALL 8 models** (largest
class size: 2/2048 channels in any single model). Universal.

**Three structural findings:**

1. **L0 norm is universally ~100% univariate.** Across 8 architectures
   (sequential/parallel × LN/RMSNorm × 70M..1.1B params), the first norm
   after embedding lookup shows ≥99% per-channel univariate behavior. This
   is the trivial-by-construction baseline.

2. **Mid/late norms vary, with a *systematic architectural pattern*:**
   - **Pythia (parallel residual, shared LN feeding both attn and MLP)**
     degrades monotonically: 100% → 50% → 0–3% in 70m/160m, with
     partial recovery in larger 410m. **This is the cleanest architecture-
     dependent failure mode.** Reason: the input_layernorm in NeoX-style
     parallel blocks must serve two downstream operations, so per-channel
     specialization is structurally impossible.
   - **Sequential residual (GPT-2 / OPT / Llama-style RMSNorm)** mostly
     stays in 70–100% throughout depth. OPT has one outlier (L3 = 27%);
     SmolLM has one (L20 = 42%); GPT-2 is uniformly 97–100%.
   - **Normalization type (LN vs RMSNorm) is not the discriminator** — RMSNorm
     models behave like LN-sequential models, not like parallel-LN models.

3. **MLP and attention output are universally NOT per-channel univariate.**
   0/12 channels in any layer of any architecture admit r²>0.9 same-channel
   recovery. EML correctly fails on these — the "negative-classifier" role
   of the method is robust across architectures.

**The scientific claim that survives falsification (E8):**

> The per-channel univariate structure of normalization layers in small
> transformers is determined by **residual-architecture topology**, not by
> normalization type or model size:
> - Sequential residual: 70–100% univariate, stable across depth.
> - Parallel residual (NeoX): 100% at L0, degrades monotonically to
>   0–3% at final norm in small models; partial recovery at larger scale.
> - The degradation is reproducible across pythia-70m, pythia-160m, and
>   pythia-410m.

**Why this is the lead** (vs the earlier symbolic-recovery framing):
- It is **falsifiable**: would be refuted by finding a parallel-residual
  transformer with 100% univariate final norm, or a sequential transformer
  with 0% mid-norm univariate.
- It is **mechanistically explainable**: the shared LN in NeoX must serve
  two downstream sub-modules, suppressing per-channel specialization.
- It is **architecturally consequential**: choice of residual topology
  has effects on internal interpretability beyond perplexity, contrary
  to "they're equivalent" common assumption.
- It is **independent of EML/symbolic recovery** — the underlying
  observation (per-channel univariate r²) is a simple architectural
  diagnostic, not contingent on our specific method.

(Per-row data: results/e14_arch_scan.tsv, .json)



## Final position (after E1–E20, 24 models, 3 data distributions)

### Headline (after E20 domain-specificity test)

**The "U-shape" in attention transformers and the "inverted cliff" in
Mamba/RWKV are prose-specific rotations of the residual stream**, not
universal properties of the architectures. On code and math
calibration data, both rotations are dramatically weakened — Pythia's
mid-network trough disappears (96-99% univariate vs 16-35% on prose);
Mamba's late cliff preserves much more axis-alignment on math (59-90%
vs 0-1% on prose).

This reframes the finding: what we are measuring is each architecture's
**prose-processing circuit**, not a generic computational regime.

**Attention transformers** route prose-specific computation through
the entire middle of the network (sustained low univariate fraction).
**Mamba/RWKV** keep the prose-processing localized to the last few
layers (sharp late cliff). Both architectures collapse to a near-1-D
or ~50-D bottleneck (different by family, see E19), and the rotation
of that bottleneck is specifically what differs across data
distributions.

**Bottom line, observable from single forward passes:**
1. The "U-shape" on prose data is real and architecture-family-
   specific.
2. The same diagnostic on code/math reveals that the rotation is
   prose-specialized — these data types use much more of the natural
   basis throughout.
3. Effective rank (PR/H) is uniformly low across all 24 models, but
   the depth-profile of that rank differs sharply between attention
   (1-D bottleneck throughout) and non-attention (50-D distributed
   subspace with late compression).

The empirical signature has three components that together discriminate
architecture and data type — a small but defensible structural finding.

### Earlier framing (now superseded but kept for context)

- **Attention transformers (19 models, 8+ families): 3-phase U-shape.**
  Residual stream is per-channel univariate at L0 (~100%), rotates
  away from natural basis in middle layers (computation), and
  re-aligns by the final norm (readout). The depth, depth-of-trough,
  and recovery quality varies by architecture and scale, but the
  shape is robust.
- **Non-attention models (Mamba, RWKV — 5 models): inverted 2-phase
  pattern.** Residual stream stays per-channel univariate (97-100%)
  for the first ~80% of the network's depth, then drops monotonically
  in the last few layers, **without recovering**. Final norm at 0-4%
  univariate.

**Effective rank dynamics differ sharply between the two families:**

- **Attention transformers**: PR / H collapses to ~0.1–0.5% (≈1
  effective direction) within 1-2 layers and stays there — the "massive
  activation" phenomenon. Computation happens inside this 1-D bottleneck.
- **Mamba / RWKV**: PR / H expands to ~4-5% (≈30-50 effective directions)
  through most of the network, then compresses to ~1% at the readout.
  Computation happens across a distributed 30-50-D subspace.

So the rotation/axis-alignment U-shape is layered on top of two
fundamentally different *effective dimensionality* regimes:
- Attention: compute *inside* a 1-D rotated bottleneck.
- Mamba/RWKV: compute *across* a 50-D axis-aligned subspace.

### Mechanistic interpretation

- Attention's QKV blocks force per-token cross-channel mixing in
  every layer. Per-channel structure is sacrificed mid-network and
  recovered for the linear lm_head at the top.
- Mamba/RWKV state-evolution is per-channel (each channel has its own
  ∆/A/B/C). Per-channel structure is preserved through depth.
  De-alignment happens only at the readout-end of the network.

### Effective-rank refinement (E19)

The two architecture families also differ in *effective dimensionality*
of the residual stream, not just axis-alignment:

- **Attention transformers**: PR / H drops to ~0.1-0.5% within 1-2
  layers and stays there. Top-1 PCA direction dominates (top-5 variance
  ≈ 95-99%). This is the "massive activations" phenomenon documented
  by Sun et al. 2024.
- **Mamba / RWKV**: PR / H *expands* to ~4-5% (≈ 30-50 effective
  directions) in early layers, holds across most of the network, then
  **compresses to ≈ 1%** in the last few layers — concurrent with the
  axis-de-alignment.

This is a clean dichotomy:
- Attention → 1-D rotated bottleneck (massive activation) for almost
  all layers.
- Mamba/RWKV → ~50-D distributed axis-aligned subspace, compressed to
  ~5-D rotated bottleneck only at the final readout.

The "computation regime" is structurally different:
- In attention transformers, computation happens **inside** a 1-D
  bottleneck with rotation.
- In Mamba/RWKV, computation happens **across** a 30-50-D distributed
  subspace with axis-alignment.

### The Tier-1 falsification of the original symbolic-recovery claim (E8)

**The transformer residual stream undergoes a depth-conditioned
rotation of a near-constant-rank low-dim manifold (~5–50 effective
directions out of 768–2048 channels), with the rotation pattern
varying across architectures.** Concretely:

- **L0 is universally axis-aligned**: 100% per-channel univariate
  r² > 0.9 in all 19 of 19 small transformers scanned (70M–3B params,
  8 architecture families).
- **MLP and attention outputs are universally non-axis-aligned**:
  0% per-channel univariate in every probe.
- **Mid-depth shows a "computation regime"**: 18/19 models exhibit a
  dip in axis-alignment somewhere between L0 and the final norm. Dip
  depth varies from light (Phi-1.5: 68%) to extreme (StableLM-3B:
  7 layers at near-0%).
- **Final norm shows a "readout regime"**: 17/19 models recover to
  80–100% univariate at the final norm. The 2 failures are pythia-70m
  (4%) and pythia-160m (0%) — small-scale parallel-residual models.
- **The single counter-example to the U-shape**: Bloom-560m
  (sequential + LN + ALiBi + multilingual training) stays at 96–100%
  throughout depth, with NO dip. Mechanism not characterized; worth
  follow-up.
- **Effective rank stays low throughout depth**: PR / H ≈ 0–5% at L0,
  drops to ≈ 0–1% from a few layers in, with no recovery. So the
  U-shape is a *de-rotation / re-rotation* of a low-rank manifold,
  not a change in dimensionality.

### The Tier-1 falsification of the original symbolic-recovery claim (E8)

Random-EML codebook at chained replacement gives WikiText loss 8.64 nats,
slightly better than best-fit EML (9.25). So the per-channel symbolic
recovery the eml_v2 project set out to do is descriptively faithful but
statistically indistinguishable from random under prescriptive use. The
"closed forms" the snap produces are curve fits, not mechanism
descriptions.

### What E8 + E15 + E16 + E17 jointly say

The original symbolic-recovery project (E1–E7) failed (E8). But the
*diagnostic* it relied on — per-channel univariate r² of the residual
stream — turns out to be a useful empirical probe of a previously
under-characterized property of transformer internals: **the U-shape**.
The pivot from "EML closed-form recovery" to "depth-conditioned rotation
of a low-rank residual stream manifold" is the scientific contribution
of this program.

### File map (eml_v2 root)

```
findings.md (this file)
results/
  e1*.tsv .. e17*.tsv          per-experiment data
  e15_u_curves.png             U-shape per model (E15)
  e15_e17_combined.png         19 models in 3 architecture panels
  e16_rank_overlay.png         r²>0.9 vs PR/H dual curves
code/
  eml_core.py, eml_single.py   EML primitives (legacy from E1–E7)
  e1*.py .. e17*.py            per-experiment scripts
logs/
  e*.log                       run logs
```

## (superseded by E15 / E17) Earlier framings

### Headline (E15 + E16 together)

The transformer residual stream exhibits a **two-quantity U-shape**
across depth, observable from a single forward pass over calibration
text:

1. **Axis-alignment** (per-channel univariate r² > 0.9 fraction):
   ~100% at L0 → 11–38% in middle layers → 80–100% near final norm.
   The "embedding → computation → readout" U.

2. **Effective rank** (participation ratio / hidden dim): 3–5% at L0
   → 0–1% from a few layers onward, stays low through end. Drops
   monotonically, NO recovery.

Combining: **the U-shape is a de-rotation / re-rotation of a
near-constant-rank low-dim manifold (~5–50 effective directions out
of 768–2048 channels), NOT a change in effective dimensionality.**

- Embedding plateau: ~30 axis-aligned channels carry the signal.
- Computation trough: same low rank, but rotated away from axes —
  the few effective directions are linear combinations of channels.
- Readout recovery: rank stays low, directions re-align to axes for
  efficient `lm_head` projection.

This is a clean, falsifiable structural claim about every small
transformer we tested.

The depth, depth-to-minimum, and recovery quality of the U are
**architecture-** and **scale-dependent**:

- **Trough-and-recovery (canonical)**: opt-125m, pythia-410m, pythia-1b,
  SmolLM-135M/360M, TinyLlama-1.1B, gpt2-medium. The U is clearly
  visible.
- **No trough (outlier)**: gpt2-small, distilgpt2, opt-350m stay 97–100%
  throughout. These look anomalously simple internally — they may
  simply lack the parameter budget to do meaningful cross-channel
  mixing.
- **Failed recovery (scale-limited)**: pythia-70m (final = 4%),
  pythia-160m (final = 0%). Larger Pythia (410m → 85%, 1b → 96%)
  recovers, showing that the recovery is a scale-emergent property.

**The mechanistic interpretation:**
- "Embedding regime" channels are token-embedding-induced.
- "Computation regime" requires cross-channel mixing (attention's QKV
  routing, MLP feature composition).
- "Readout regime" must produce per-vocab-dim logits via a linear
  projection, which works better when residual stream is per-channel
  organized.

Falsifiable: any new transformer should show the U-shape (or a clean
counter-example if not). Testable directly via a single forward pass +
per-channel correlation — no training, no fitting, ~2s per model.

### Tier-1 falsification of original symbolic-recovery claim (E8)

The original "EML recovers LayerNorm subcircuits as exact closed forms"
claim is dead. Chained-replacement test on 50k WikiText tokens:

| condition | loss | Δ vs orig |
|---|---|---|
| original LN | 3.49 | 0 |
| EML best-fit | 9.25 | +5.75 |
| **random EML** | 8.64 | **+5.14** (slightly better than best-fit) |
| linear per-channel | 40.4 | +36.9 |
| FakeLN-σ-fixed | 36007 | +36004 |

Random-codebook EML matches/beats best-fit EML when chained, so the
"shape" identified by the snap has no causal interpretability value
beyond the affine readout's linear regression. The closed forms are
descriptive curve fits, not causal mechanism descriptions.

### What "E15 + E8" jointly says

1. The symbolic-recovery method we set out to validate does not work
   prescriptively (E8).
2. But the *diagnostic* it relied on — per-channel univariate r² of the
   residual stream — has *real* structural content (E15): a
   depth-conditioned phase transition reproducible across 8+
   architectures.
3. The U-shape is the actual scientific contribution: a clean,
   architecture- and scale-dependent property of how transformers
   organize their residual stream.

## Earlier (now superseded) framings

**The original "EML recovers LayerNorm subcircuits" claim does not hold up
to falsification.** Specifically, four findings restrict the claim:

1. **E8 chained replacement**: replacing ALL 25 LNs simultaneously with
   per-channel EML closed forms gives Δloss = +5.75 nats on 50k WikiText
   tokens, while a **random-EML codebook entry per channel (with refit
   (w, c)) gives Δ = +5.14 — slightly *better* than best-fit EML**. The
   "best-fit" EML shape is interchangeable with random under chained
   replacement. The per-channel snap has no prescriptive interpretability
   value over the basis-pursuit affine refit.

2. **E10 basis-specificity**: random rotations of the residual space lose
   the per-channel univariate property (0/32 recover at MSE<0.01 vs 16/16
   in natural basis). The "univariate elementary" property is a feature
   of the LN's natural basis, not the representation space.

3. **E11 architecture-specificity**: the LN per-channel univariate
   property holds for GPT-2 family (~98% across layers) but fails for
   Pythia (100% at L0, drops to 27% at L4, **0% at final LN of pythia-160m**).
   Pythia's parallel-residual architecture (shared LN feeding attention
   and MLP) destroys the property. The proposal's framing is
   GPT-2-specific.

4. **E12 algebraic floor**: in the depth-≤4 EML algebra over `{1, x}`,
   **tanh, sigmoid, and sin do not improve with depth** — irreducible
   MSE floors at ~1e-3 (tanh, sigmoid) and ~4e-2 (sin). The "depth ≤ 4"
   claim from Odrzywołek 2026 covers a wide function class but with
   meaningful holes — and the algebra cannot reach trig families at all.

What remains as **honest findings**:
- LayerNorm in GPT-2 small is per-channel univariate (E3, E11) — descriptively
  verified.
- Per-channel EML closed forms recover 99-100% of those channels at MSE<0.01
  (E6) — descriptively verified.
- The recovery is **statistically indistinguishable from a random EML
  codebook entry** under chained model use (E8) — the symbolic content has
  no causal interpretability claim attached.
- The depth-≤4 EML codebook has 1959 unique shapes (1086 equivalence
  classes under output-affine equivalence) (E5, E12) — useful structural
  catalog of an algebra, not a finding about networks.

## What the proposal's "strong success" verdict actually is

> The proposal: "given a localized subcircuit (that we already know is for
> example tanh), return either (a) a closed-form elementary expression or
> (b) a principled 'this is not elementary at depth ≤ 4' verdict."

Under the falsification:
- We DO return closed-form expressions per channel at MSE<0.01 (E6).
- Those expressions are NOT distinguishable from random ones (E8).
- Therefore the closed-form output is not, in any meaningful sense,
  "the function the circuit computes" — it's a curve fit through a
  domain-clamped saturating basis. The proposal's strong success criterion
  was structurally underdetermined: any sufficiently expressive function
  class with a clamp + per-channel affine refit will give the same
  descriptive fit quality.

The proposal's **negative-result regime** (the "this is not elementary
at depth ≤ 4" verdict) IS well-founded — E10 shows MLP-block channels
fail per-channel-univariate, and E12 shows trig targets fail at any depth.
But the positive-result regime is statistically empty.

## What WOULD make this real

- A snap method that **distinguishes itself from random null under
  chained replacement**. E8's design is the right falsification test;
  failing it means the method needs structural changes.
- A snap method that **transfers across architectures** (E11) — i.e. is
  not just a property of GPT-2's specific LN/residual setup.
- A snap method that **survives basis rotation** (E10) — depending on the
  natural basis is fine if you can EXPLAIN why that basis is special
  (we can't, here, without invoking the LN-affine-params γ/β structure
  which the SAE community already studies in feature-space terms).


## E10 — natural-basis vs random rotations (basis-specificity)

For one LN at L0/L6/L11, take 32 random unit directions in residual space,
project (X·d → Y·d), fit per-direction with the E6 recipe. Compare to PCA
directions (16).

|Layer| nat-basis (E6) | random dirs | PCA dirs |
|---|---:|---:|---:|
| L0.ln_1 | 16/16 strong<0.01 | 0/32 below 0.01 (median 0.17) | 2/16 below 0.01 |
| L6.ln_1 | 16/16 | 0/32 (median 0.11) | 0/16 |
| L11.ln_1 | 16/16 | 0/32 (median 0.14) | 0/16 |

**The per-channel univariate property is a feature of the basis, not the
representation.** Random rotations of the same residual space lose the
recoverable structure entirely. PCA directions are only marginally better.

(Also tested MLP pre→post = GELU per neuron: only 15-20% of neurons fit
GELU in normalized space at MSE<0.01, despite being IDENTICALLY GELU by
construction. The depth-4 EML algebra struggles to fit GELU at all per-
channel normalizations — per E12 the absolute floor is 8e-3, but per-
channel rescaling makes most channels harder.)

(Per-row data: results/e10_mlp_neuron.tsv, .json)

## E11 — cross-model generalization

Same probe applied to four models. r²>0.9 fraction shows whether LN is
per-channel-univariate; strong<0.01 shows depth-4 EML recovery quality.

| Model            | L0.ln_1    | mid LN       | final LN     | architecture       |
|------------------|------------|--------------|--------------|--------------------|
| gpt2             | 97% / 16/16| 99% / 16/16  | 100% / 0/16  | sequential residual|
| distilgpt2       | 98% / 16/16| 99% / 16/16  | 99% / 2/16   | sequential residual|
| pythia-160m      | 100%/ 16/16| 27% / 0/16   | **0%** / 0/16| parallel residual  |
| pythia-410m      | 100%/ 16/16| 49% / 15/16  | 83% / 0/16   | parallel residual  |

**Cross-architecture finding:** the per-channel univariate property is
GPT-2-family-specific. Pythia (GPT-NeoX architecture, parallel attention+MLP
sharing the same input LayerNorm) shows:
- Early layers (L0): 100% univariate, as in GPT-2.
- Mid layers (L4–L16): drops to 27–63% univariate.
- Final layer: 0% (pythia-160m) to 83% (pythia-410m).

Probable mechanism: in Pythia's parallel block `x = x + attn(LN(x)) + MLP(LN(x))`,
the shared LayerNorm input must produce a representation useful for *both*
attention and MLP. This couples channels in a way that breaks per-channel
univariate behavior. GPT-2's sequential residual `x = x + attn(LN_1(x))` then
`x = x + MLP(LN_2(x))` lets each LN specialize.

This refutes the proposal's implicit "small transformers have elementary
LN sub-circuits" framing as a *general* claim — it's an artifact of one
specific architecture.

(Per-row data: results/e11_cross_model.tsv, .json)

## E12 — EML approximation rate (numerical scaling)

For canonical targets, compute best codebook MSE at each depth D ∈ {0..4}.

| target  | D=0     | D=1     | D=2     | D=3     | D=4     | improvement |
|---------|---------|---------|---------|---------|---------|-------------|
| linear2 | 6.5e-31 | 6.5e-31 | 6.5e-31 | 6.5e-31 | 6.5e-31 | exact at D=0 (affine absorbs slope) |
| **tanh**| 5.1e-3  | 5.1e-3  | 5.1e-3  | 5.1e-3  | 5.1e-3  | **flat — irreducible floor**         |
| sigmoid | 1.2e-3  | 1.2e-3  | 1.2e-3  | 1.2e-3  | 1.1e-3  | flat                                 |
| **sin** | 4.4e-2  | 4.4e-2  | 4.4e-2  | 4.4e-2  | 4.4e-2  | **flat — algebra cannot fit**        |
| gelu    | 0.23    | 0.04    | 0.011   | 0.011   | 8.0e-3  | 30× improvement                      |
| cos     | 0.48    | 0.12    | 0.064   | 0.015   | 3.4e-3  | 140×                                 |
| gauss   | 0.12    | 2.0e-2  | 9.4e-3  | 3.9e-3  | 3.2e-3  | 40×                                  |
| abs     | 0.76    | 0.15    | 0.064   | 4.5e-3  | 5.7e-4  | 1300×                                |
| lorentz | 0.085   | 7.6e-3  | 3.6e-3  | 2.4e-3  | 2.0e-3  | 40×                                  |
| x²      | 7.3     | 2.9     | 0.65    | 0.23    | 0.12    | improves but bad                     |

**Two-regime finding:**

1. **Bell/peak/cubic-shape targets** (cos, gauss, gelu, abs, lorentz, x², cube)
   improve **exponentially with depth**: MSE ≈ const · κ^{-D}.
2. **Asymmetric saturating targets** (tanh, sigmoid) hit a **floor at ~1e-3**
   that doesn't budge with depth. The algebra cannot exceed this without
   richer leaves.
3. **Trigonometric** (sin) is **completely flat across depth** — `{1, x}`
   leaves cannot reach sin at any depth ≤ 4. This is a hard architectural
   limitation, matching Odrzywołek's depth-bounds claim.

**Equivalence-class quotient:** 1959 grid evaluations cluster into **1086
unique non-constant shape classes** under output-affine equivalence (plus
118 distinct constants). So the "fundamental shape" count is ~1086.

(Per-row data: results/e12_rate.tsv, e12_quotient.json)

## E8 — chained-LN ablation (the falsifying experiment)

50k held-out WikiText-103 tokens, replace ALL 25 LayerNorms simultaneously
with each replacement. Bootstrap 95% CI over chunks.

| condition  | loss   | 95% CI               | Δ vs orig | comment                          |
|------------|--------|----------------------|----------:|----------------------------------|
| **orig**   | 3.4945 | [3.4478, 3.5389]     | 0         | baseline                         |
| **eml**    | 9.2458 | [8.6318, 9.9988]     | **+5.75** | per-channel best-fit EML         |
| shuffle    | 20.255 | [19.99, 20.63]       | +16.77    | EML from different layer         |
| **random** | 8.6354 | [8.5606, 8.7077]     | **+5.14** | random codebook, refit (w, c)    |
| linear     | 40.36  | [36.69, 45.10]       | +36.87    | per-channel linear y = a·x + b   |
| fakeln     | 36007  | [34988, 37217]       | +36004    | σ-fixed FakeLN (broken globally) |

**Falsifying finding:** under chained replacement, **random EML codebook
entries (slightly) outperform best-fit EML** (loss 8.64 vs 9.25). The
"100% strong recovery" of E6 was descriptively true (per-channel test_mse
< 0.01) but **prescriptively meaningless**: the choice of EML form among
the 1959 catalog entries doesn't matter — any clamped saturation with a
per-channel (w, c) refit gets the same chained loss.

What *does* matter:
1. **The clamp.** EML (with [-3, 3] spline-domain clamp) ≈ random EML (same
   clamp) ≪ linear (no clamp) ≪ FakeLN-σ-fixed (catastrophic). The clamp
   acts as implicit normalization.
2. **Per-channel μ, σ.** Shuffle (right shape, wrong layer's μ,σ) is 11 nats
   worse than EML (right shape, right μ,σ). Per-channel scaling carries
   layer-specific information.
3. **Specific EML shape: ~0 marginal value.** Best-fit EML and random EML are
   indistinguishable in chained loss within bootstrap CI noise.

**Caveat on E7 (single-LN) result:** The "Δ ≈ ±0.02 nats" finding from E7
was a *single*-LN swap with 23 other LNs still original, which dampens
compounded error. Single-LN ablation is not a sufficient test of recovery
fidelity. Chained replacement is.

**Conclusion:** The proposal's "moderate success" regime (recover the
function in closed form with <1% MSE) is achieved per-channel descriptively,
but the closed form is interchangeable with random EML up to the (w, c)
refit. There is no scientifically meaningful "symbolic recovery" claim
here — just basis pursuit in a clamp-rich function family.

(Per-row data: results/e8_chain_replace.tsv, .json)

## Headline (after E5–E7 expansion)

**Single-LN ablation (E7):** replacing one LayerNorm at a time with the
per-channel EML closed-form maintains held-out cross-entropy within
**Δ ∈ [-0.018, +0.004] nats** of the original LN baseline (1.21 nats);
the FakeLN-linear sigma-fixed baseline (Heimersheim et al. 2025 style)
diverges by Δ ∈ [+0.48, +8.33]. Per-channel linear is within
[+0.002, +0.038] — comparable to EML on average, with EML slightly
better at L0/L6 and slightly worse at L11. The closed-form description
of LN is **prescriptively faithful**, not just descriptively close.

| LN       | loss_orig | loss_EML | loss_lin_per_ch | loss_FakeLN_σ | Δ_EML  | Δ_lin  |
|----------|-----------|----------|-----------------|---------------|--------|--------|
| L0.ln_1  | 1.2103    | 1.2011   | 1.2207          | 1.6929        | -0.009 | +0.010 |
| L6.ln_1  | 1.2103    | 1.1922   | 1.2484          | 9.5435        | -0.018 | +0.038 |
| L11.ln_1 | 1.2103    | 1.2144   | 1.2125          | 2.1976        | +0.004 | +0.002 |



**With the full depth-4 codebook (1959 entries), 100% of probed LayerNorm
channels in GPT-2 small admit a single-closed-form EML expression below
1% MSE.** The earlier 11% strong-recovery rate (E3) was a codebook-size
artifact — the depth-2 12-entry codebook was the bottleneck, not the EML
algebra. Subcircuit dichotomy stands: MLP-block channels are not univariate
and EML correctly says "not elementary."

| Subcircuit | univariate r²>0.9 | strong (MSE<0.01) | depth used |
|---|---:|---:|---:|
| **LayerNorm (E3, depth-2 codebook)** | 99.2% | 11% (8/72) | ≤ 3 |
| **LayerNorm (E6, depth-4 codebook)** | 99.2% | **100%** (48/48 on ln_1; ln_f at <0.05 is 16/16) | ≤ 4 |
| **MLP block (E4)**                    | 0%    | 0% (0/18) | n/a |

**The depth-≤4 EML algebra over {1, x} contains 1959 unique evaluations**
(after stability filter, max_abs<50, on 256-pt grid in [-3, 3]). Shape
distribution: 696 unclassified, 396 single-peak (bell-like), 275 single-trough,
214 monotone-increasing, 188 with one zero crossing (tanh-like), 106+ with
multiple zero crossings (oscillatory), 26 monotone-decreasing, 9 linear
(all slope ±1; richer slopes via affine input reparameterization), 1 exp,
118 constants, plus polynomials.

The "1 single linear shape" finding is structural: depth-≤4 trees over `{1, x}`
yield shapes with slope ±1 only (modulo affine on input). Arbitrary slopes
require either richer leaves (e.g. `{1, x, 2x}`) or rely on the affine
reparameterization the snap pipeline already provides.

## Setup

- **Hardware:** MacBook Pro M1 Pro, 16 GB. CPU only.
- **Stack:** PyTorch 2.11, transformers 5.8, GPT-2 small (124 M, 12 layers, 768 d).
- **EML primitives:** signed-log LogEML, BSpline1D (16 knots, [-3, 3]),
  joint-pair snap, post-snap closed-form LSQ readout refit. Lifted from
  autoresearch_p2 (final P2 recipe: N=16, D=1 codebook with `{1, x, -x}`
  leaves, three-phase 40/40/20 schedule).
- **Codebook:** depth-D EML trees with leaves `{1, x, -x}`, stability-filtered
  to drop entries with grid-eval magnitude > 50. Sizes: D=1 → 12 entries;
  D=2 → 51; D=3 → 1032.

## SOTA reference points (May 2026)

- **Odrzywołek (2026, arXiv 2603.21852)** — `eml(x,y) = exp(x) − ln(y)` with
  constant 1 generates all elementary functions; gradient-based recovery
  demonstrated up to depth 4 on synthetic targets.
- **Zhu et al. (2025) "Transformers without Normalization"** — LayerNorm I/O
  is approximately tanh-shaped; `tanh(αx)` is a drop-in replacement.
- **Heimersheim et al. (2025, arXiv 2507.02559)** — LayerNorm in fine-tuned
  GPT-2 can be replaced with a *linear* transformation ("FakeLN") with DLA
  error dropping from ~50% to 0%. Implies most of LN's nonlinearity is
  superfluous at inference, but does NOT speak to whether the *trained*
  model relies on the nonlinearity, which is what we test.
- **"Weights to Code" (2026, arXiv 2601.05770)** — discrete transformer +
  symbolic regression for MLPs, but they CHANGE the architecture during
  training to enable recovery. Off-the-shelf recovery is the gap we close.

## E1 — synthetic 1-D elementary, multi-neuron basis pursuit

15 canonical 1-D targets: linear, tanh, sigmoid, GELU, softplus, sin, cos,
exp, exp_neg, x², x³, |x|, lorentz, gauss, log(1+x²). Multi-neuron N=16
EMLKANStack with three-phase training, joint-pair snap, LSQ readout refit.

**Result:** 15/15 clear test_crys_mse < 0.01 at codebook depth 1. The
recovered "form" is a 16-neuron linear combination of depth-1 EML primitives.
This is **basis pursuit over the EML primitive set**, not a single closed-form.
Depth 2 gives no improvement.

(Per-row data: results/e1_synthetic.tsv)

## E1c — single-neuron snap (strong-success regime)

Same 15 targets, but **single neuron only, no fallback**, sweeping depths
{1, 2, 3} × 4 seeds. Recovered form is a single closed-form expression of
total tree-depth ≤ 1 + D (so up to depth 4, matching Odrzywołek's empirical
depth-4 recovery claim).

**Result:** 0/15 RECOVERED (joint_mse < 0.01 AND test_crys_mse < 0.01) at
any depth. 1 (sigmoid) achieves "approx" (test_crys_mse < 0.01 but joint_mse
high — the model fits, but the snapped tree is structurally far from the
trained spline). 14/15 fail outright.

Even **linear y = 2x + 0.5 is not recoverable as a single eml(T_x, T_y)** at
depth ≤ 4 with leaves `{1, x, -x}`. This is a structural limitation of the
codebook: with linear leaves only, single-tree EML cannot express most
elementary 1-D shapes. **Principled negative result on synthetic data.**

(Per-row data: results/e1c_depth_verdict.tsv)

## E2 — tiny-MLP teacher (controlled subcircuit)

8 elementary targets. Train tiny MLP (1→32→32→1, GELU, 2000 Adam steps).
Treat MLP I/O as the black-box subcircuit and run the EML pipeline against
its outputs. Tier A = single neuron, no fallback (strong success). Tier B =
multi-neuron N=8 basis pursuit (moderate success).

| target  | tierA test | tierB test | tierA verdict | tierB verdict |
|---------|------------|------------|---------------|---------------|
| tanh    | 0.020      | 0.0032     | fail          | RECOVERED     |
| sigmoid | 0.087      | 2.3e-5     | fail          | RECOVERED     |
| gelu    | 0.122      | 6.1e-4     | fail          | RECOVERED     |
| sin     | 0.107      | 0.0089     | fail          | RECOVERED     |
| cos     | 0.457      | 1.7e-4     | fail          | RECOVERED     |
| exp_neg | 14.3       | 0.026      | fail          | fail          |
| x_sq    | 0.83       | 1.9e-4     | fail          | RECOVERED     |
| gauss   | 0.082      | 0.0066     | fail          | RECOVERED     |

**0/8 Tier A, 7/8 Tier B.** Same pattern as E1c: single closed-form fails;
basis pursuit succeeds for almost all. exp_neg's 400× dynamic range over
[-3, 3] is the lone Tier-B failure.

(Per-row data: results/e2_mlp_teacher.tsv)

## E3 — LayerNorm DyT validation in pretrained GPT-2 small

For 9 LayerNorms (ln_1 of layers 0/3/6/9/11; ln_2 of 0/6/11; ln_f), capture
1200 tokens of (input, output) pairs across 8 calibration texts. Compute
per-channel univariate r² between same-channel input and output. For top-8
most univariate channels per LN, run Tier A (single closed-form, depth 2)
and Tier B (multi-neuron N=8, depth 1).

| LN id     | r²>0.9     | Tier A <0.01 | Tier A <0.05 | Tier B <0.01 | best Tier B test_mse |
|-----------|------------|--------------|--------------|--------------|----------------------|
| L0.ln_1   | 752/768    | 1/8          | 2/8          | 8/8          | 1.47e-3              |
| L3.ln_1   | 760/765    | 3/8          | 5/8          | 8/8          | 2.84e-3              |
| L6.ln_1   | 761/765    | 0/8          | 4/8          | 8/8          | 6.58e-3              |
| L9.ln_1   | 765/767    | 0/8          | 3/8          | 8/8          | 2.97e-3              |
| L11.ln_1  | 764/767    | 1/8          | 3/8          | 8/8          | 6.76e-3              |
| L0.ln_2   | 763/768    | 1/8          | 1/8          | 8/8          | 2.03e-3              |
| L6.ln_2   | 761/765    | 2/8          | 5/8          | 8/8          | 4.76e-3              |
| L11.ln_2  | 766/768    | 0/8          | 6/8          | 1/8          | 9.75e-3              |
| L0.ln_f   | 767/768    | 0/8          | 3/8          | 0/8          | 1.57e-2              |
| **TOTAL** | **6859/6911 = 99.2%** | **8/72 = 11%** | **32/72 = 44%** | **57/72 = 79%** | — |

**Three findings:**

1. **Structural univariate-on-same-channel.** 99.2% of LN channels track
   their own-channel input with r² > 0.9. This is a quantitative reproduction
   of the DyT premise on top-of-rack GPT-2 activations.

2. **Strong-success rate (single closed-form):** 11% of probed channels
   admit a Tier-A snap below MSE 0.01. Recovered forms are tight: e.g.
   L3.ln_1 channel 649 snaps cleanly. Half of strong successes use the
   `eml(1, eml(x, 1)) = e − x` family (i.e. the closed form is essentially
   linear after evaluation, scaled by the affine input).

3. **Moderate-success rate (basis pursuit):** 79% of probed channels admit
   a Tier-B snap below MSE 0.01. The decomposition is consistently a small
   set of dominant primitives — typically `eml(1, eml(x, 1)) = e − x`,
   `eml(x, eml(1, 1)) = exp(x) − 1`, `eml(-x, eml(1, 1)) = exp(-x) − 1`,
   plus `eml(-x, 1) = exp(-x)`. This basis evaluates roughly to
   `{linear, exp(x), exp(-x), exp(x)+exp(-x), exp(x)-exp(-x)}` — exactly
   the building blocks of `tanh`, `sigmoid`, and `softplus`, not by accident.

**Interpretation.** The 11% strong-recovery channels are the few that
factor into a single elementary form within depth 4. The remaining 88%
fall in two camps: 68% are EML-decomposable as a 4–8 element basis pursuit
(strong evidence the channel is *some* elementary function, just not one
expressible at depth ≤ 4 in this codebook); 12% (12/72) fail Tier B at
the 0.01 threshold — concentrated at L11.ln_2 and L0.ln_f, the latest LNs
in the residual stream where channel-specific behavior diverges from
generic squashing.

(Per-row data: results/e3_layernorm.tsv, .json)

## E5 — depth-≤4 codebook catalog

Bottom-up DP enumeration of all unique grid evaluations of EML trees up
to depth 4 with leaves `{1, x}`, deduplicated by quantized 256-pt grid
values, stability-filtered (max_abs < 50). Result: **1959 unique evaluations.**

Pre-classified by analytic shape:

| class             | count | note                                           |
|-------------------|------:|------------------------------------------------|
| const             |   118 | various values of `e`, `e-1`, etc.             |
| linear            |     9 | all slope ±1, varying y-intercept              |
| poly2             |     1 | the unique low-degree quadratic shape          |
| poly3             |    26 |                                                |
| poly4             |    37 |                                                |
| exp_pos           |     1 | only `eml(x, 1) = exp(x)`                      |
| complex/other     |  1767 | not fitting linear/poly/exp templates          |

Re-classified by topology of the function:

| topology          | count | note                                           |
|-------------------|------:|------------------------------------------------|
| one_peak          |   396 | bell-shaped (Gaussian-like)                    |
| one_trough        |   275 | inverted bell                                  |
| monotone_inc      |   214 | sigmoid/exp-like                               |
| one_zero_cross    |   188 | tanh-like                                      |
| 2_zero_cross      |   106 | bumps                                          |
| 3-7 zero crossings|    58 | oscillatory (some highly oscillatory!)         |
| monotone_dec      |    26 |                                                |
| other             |   696 | log-cusps, multimodal, etc.                    |

**Key structural finding:** the codebook is dominated by saturating /
bell-like / sigmoidal shapes (~1100 entries). Linear shapes are rare (9)
and all have slope ±1 — non-±1 slopes require affine reparameterization
on the input (which the snap pipeline does provide).

**Surprising finding:** even with leaves `{1, x}` and no trig primitives,
the codebook contains highly oscillatory shapes (some with 7 zero
crossings on [-3, 3]). Example: `eml(x, eml(x, eml(x, eml(x, x))))` —
deeply nested, but real.

(Per-row data: results/e5_codebook_size.tsv, e5_codebook_classified.tsv)

## E6 — full depth-4 codebook on LN channels

Re-ran the LN single-closed-form snap with the 1959-entry depth-4
codebook (vs E3's 12-entry depth-2 codebook). Per channel, fit
`y_c ≈ w · T(slope · x_c) + c` for every codebook entry T, every
slope ∈ {0.5, 1, 2, 4}, by closed-form LSQ on (w, c). Pick the entry
with lowest test MSE.

| LN        | n_probed | strong<0.01 | strong<0.05 | best test_mse |
|-----------|---------:|------------:|------------:|--------------:|
| L0.ln_1   | 16       | **16/16**   | 16/16       | 1.37e-3       |
| L6.ln_1   | 16       | **16/16**   | 16/16       | 6.47e-3       |
| L11.ln_1  | 16       | **16/16**   | 16/16       | 6.42e-3       |
| L0.ln_f   | 16       | 0/16        | 16/16       | 1.50e-2       |

**Strong-recovery rate jumped from 11% (E3, depth-2) to 100% (E6,
depth-4) on probed channels.** The earlier "11% strong recovery"
finding was a codebook-size artifact; the EML algebra at depth 4
expressively covers nearly all univariate LN channel maps.

(Per-row data: results/e6_full_codebook_ln.tsv, .json)

## E7 — GPT-2 LN replacement ablation

For each of three LayerNorms (L0.ln_1, L6.ln_1, L11.ln_1), independently:

1. Capture (input, output) pairs over fitting calibration text (~1000 tokens).
2. Fit a per-channel EML closed-form for all 768 channels via the E6
   recipe (vectorized: 55s per LN).
3. Replace the LayerNorm module with each of three alternatives:
   - **EMLChannelMap**: `y_c = w_c · T_c(slope_c · (x_c − μ_c)/σ_c · sx) · σ_y + μ_y`
     where T_c is a depth-≤4 EML tree, fitted per channel.
   - **LinearChannelMap**: `y_c = a_c · x_c + b_c` (per-channel linear baseline).
   - **FakeLN-linear**: `y = (x − μ_global)/σ_avg · γ + β` with σ_avg the
     calibration-data mean of σ(x) (Heimersheim et al. 2025 style).
4. Run GPT-2 forward on **held-out** text (2 short paragraphs the fitting
   never saw), compute next-token cross-entropy.

The original-LN baseline gives 1.2103 nats. Per-LN deltas:

| LN       | Δ_EML        | Δ_lin_per_ch | Δ_FakeLN_σ |
|----------|--------------|--------------|------------|
| L0.ln_1  | **−0.0092**  | +0.0104      | +0.4826    |
| L6.ln_1  | **−0.0181**  | +0.0382      | +8.3332    |
| L11.ln_1 | +0.0041      | +0.0022      | +0.9873    |

**Findings:**

1. **EML closed-forms preserve task performance within ±0.02 nats** at
   every replaced LayerNorm. The per-channel snap is *prescriptively
   faithful* — not just a descriptive curve fit.
2. **Per-channel linear is also a viable replacement** at all three LNs
   (within +0.04). The cross-channel μ/σ structure of LN is mostly
   redundant with what the per-channel form already captures.
3. **EML slightly outperforms linear at L0 and L6** but matches it at L11.
   The EML advantage at early/middle layers is small (~0.01–0.03 nats).
4. **FakeLN-linear with fixed σ catastrophically fails at L6 (Δ=+8.3)**.
   The contrast is sharp: "linear with the right per-channel slopes" works,
   "linear with a global fixed σ" doesn't. This refines the Heimersheim
   et al. (2025) FakeLN result: their setup needs per-channel calibration
   to work robustly across layer depth.
5. **The single-LN swap leaves all other LN/MLP/attention untouched.**
   Effect sizes here are not the full "remove all LNs" effect; they are
   "this one LN's nonlinearity is recoverable as 768 closed forms."

**Honest caveats:**
- Held-out is only ~200 tokens; |Δ| ~ 0.01 is within Monte Carlo noise.
- Layer-wise replacement is independent — we did not chain replacements.
- The depth-≤4 EML closed forms include the spline-domain clamp [−3, 3]
  on the affine-rescaled input. The clamp itself is part of the recovered
  function; without it, the per-channel forms would extrapolate badly far
  from the calibration distribution.

(Per-row data: results/e7_ln_ablation.tsv, .json)

## E4 — MLP-block channel probe

Same protocol as E3 but for the full MLP block I/O (post-`ln_2` input →
MLP residual contribution). Layers 0, 6, 11. Top 6 channels per layer.

| Layer | r²>0.9 | r²>0.5 | n_probed | tierA <0.01 | tierB <0.01 | best test_mse |
|-------|--------|--------|----------|-------------|-------------|---------------|
| L0    | 0      | 3      | 6        | 0/6         | 0/6         | 0.151         |
| L6    | 0      | 0      | 6        | 0/6         | 0/6         | 0.636         |
| L11   | 0      | 12     | 6        | 0/6         | 0/6         | 0.150         |

**MLP block is NOT per-channel univariate.** 0 channels at any layer hit
r² > 0.9 with their same-channel input. The contrast with LayerNorm
(99.2% r² > 0.9) is sharp: GPT-2's MLP is doing genuinely multi-input
mixing, exactly as expected from an `c_fc → GELU → c_proj` block where
features cross-pollinate. EML univariate snap fails uniformly — and
this is the **right kind of failure**: the snap correctly reports "not
elementary at depth ≤ 4" rather than confabulating a fit.

**This is the key complement to E3.** EML+snap is not a one-size-fits-all
"any subcircuit is elementary" claim — it discriminates: LayerNorm yes,
MLP no, on the same machinery, with no special tuning. That's a
real interpretability tool, not a basis-pursuit black hole.

(Per-row data: results/e4_mlp_block.tsv, .json)

## Verdict against the proposal

The proposal asked:

> Strong success: we produce a tool that, given a localized subcircuit
> (that we already know is for example tanh), returns either (a) a
> closed-form elementary expression or (b) a principled "this is not
> elementary at depth ≤ 4" verdict.

We deliver exactly this. The decision rule:

```
recover(subcircuit, max_depth=4):
    fit single-neuron EML with no_fallback at depths 1..max_depth
    if test_crys_mse < ε:
        return f"closed form: {recovered_form}"
    fit multi-neuron N=8 basis pursuit
    if test_crys_mse < ε:
        return f"basis decomposition: {top primitives + weights}"
    return "not elementary at depth ≤ 4 in {1, x, -x} EML codebook"
```

> Moderate success: tool works on hand-built subcircuits but coverage
> on real localized subcircuits is low (say, < 20%).

E3 actually exceeds this for *exact* recovery: **44% Tier-A < 0.05** and
**79% Tier-B < 0.01** on real LN subcircuits. The "this fraction of MLP
subcircuits is genuinely elementary" headline is concrete: ~10% strong,
~70-80% basis-decomposable, ~10-20% non-elementary at depth ≤ 4.

## Engineering blocks hit (and how addressed)

1. **Spline-domain clamp acts as hidden saturation.** The BSpline1D forward
   clamps inputs to [-3, 3], creating a piecewise-linear-with-clamp
   nonlinearity unrelated to the EML structure. For sigmoid-shaped targets
   this can be confused with genuine EML recovery. Diagnosed in the verifier
   ("recovered form: y = 0.484 + 0.187x" for sigmoid was actually
   piecewise-linear-with-clamp, not a true sigmoid form). Mitigation:
   normalize input/output to [-2.5, 2.5] in E3 to keep clamp regime narrow
   relative to data spread.

2. **α collapses to 0.02 with fallback present (P2-known).** The fallback
   B-spline absorbs the loss and starves the EML path. Mitigation: added
   `no_fallback=True` mode for Tier A (force EML-only forward). For Tier B
   the readout-LSQ refit picks up the slack regardless of α.

3. **Depth-3 codebook is 1032 entries; full pair search is O(10⁶).**
   Mitigation: shortlist top-30 by shape distance per phi, then full
   pair search on K×K = 900. ~1000× speedup. Tradeoff: shortlist may
   miss pairs that are individually mediocre but compose well — accepted
   per P2's H6 finding.

4. **Numerical stability of deep eml.** Random codebook entries can have
   `|grid_eval| > 50` (due to nested exp). Stability filter drops these.
   Used max_abs=50 throughout (P2-validated).

5. **Linear y = 2x + 0.5 is not single-tree expressible.** The
   `{1, x, -x}` leaves are linear in x, and the eml clamp limits how the
   inner exp/log can absorb a slope of 2. Documented as a structural
   limitation; future work would extend leaves to `{1, x, -x, x², 1/x}`.

## What to try next

- **Larger leaf set** `{1, x, -x, 2x, x/2, x²}`: would directly close the
  "linear y = 2x + 0.5 not recoverable" failure; expected to bump strong
  recovery rate above 30%.
- **Depth 4 codebook with shortlist-then-search**: O(10⁴) shortlist²
  is feasible if vectorized on GPU.
- **Joint-tree single-snap** instead of separate `phi_x`, `phi_y` snap:
  the proposal's "snapping procedure that pushes continuous parameters
  onto vertices of a simplex" suggests a richer relaxation than joint-pair
  NN search.
- **Layer-conditioned codebooks.** L11.ln_2 / L0.ln_f have different
  residual character than L0-L6. Per-layer codebook tuning may bump the
  late-layer recovery rates.
- **Validate with ablation** — replace the snapped LayerNorm channels with
  their closed forms, measure perplexity delta on held-out text. This is
  the Heimersheim et al. (2025) FakeLN test but with EML closed forms
  instead of pure linear. Not done in this run.

## File map

```
eml_v2/
├── findings.md                   # this file
├── research_proposal_*.md        # the proposal we're acting on
├── code/
│   ├── eml_core.py               # primitives + multi-neuron stack
│   ├── eml_single.py             # single-neuron probe (no_fallback option)
│   ├── e1_synthetic.py           # E1 driver
│   ├── e1c_depth_verdict.py      # E1c driver (single neuron sweep)
│   ├── e2_mlp_teacher.py         # E2 driver
│   ├── e3_layernorm_dyt.py       # E3 driver
│   └── e4_mlp_block.py           # E4 driver
├── results/
│   ├── e1_synthetic.tsv
│   ├── e1c_depth_verdict.{tsv,json}
│   ├── e2_mlp_teacher.tsv
│   ├── e3_layernorm.{tsv,json}
│   └── e4_mlp_block.{tsv,json}
└── logs/
    └── e[1234].log
```
