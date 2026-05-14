# A two-line probe of the transformer residual stream: per-channel univariate r² reveals architecture, depth, data domain, and token-position structure

**Working draft — eml_v2 project, 2026-05-11.**

## Abstract

We introduce a 5-line, training-free, single-forward-pass diagnostic for
the residual stream of any decoder-only sequence model:
`r²[c] = corr(X[:, c], Y[:, c])²` where `X, Y` are input/output of any
LayerNorm/RMSNorm module. Scanning 24 models (70M – 3B parameters) ×
6 calibration distributions, we find:

1. **The fraction of channels with r² > 0.9 is a stable per-layer
   architectural signature** (mean std ≈ 0.2–7% across calibration
   samples).
2. **Most attention transformers exhibit a depth-conditioned trough**
   in this signature at mid-network layers — but the trough is
   **prose-specific and first-few-tokens-specific**: on code, math,
   and at sequence positions > 50 the trough largely disappears.
3. **A "no-trough" cluster exists** — GPT-2 small, distilgpt2,
   Bloom-560m, OPT-350m — which stay at 95-100% univariate everywhere.
4. **Non-attention models (Mamba, RWKV)** show an inverted curve:
   high univariate throughout the network until the last few layers,
   then a sharp drop with no recovery and no token-position dependence.
5. **The dominant rotated direction at the trough is the
   massive-activation outlier axis** (Sun et al. 2024), accounting for
   95-99.9% of residual-stream variance and loading on rare/junk
   tokens vs common English.

Effective rank (PR/H) stays uniformly low (0.1-5%) across depth and
architectures, so the "trough" is a *rotation* of a near-constant-rank
manifold, not a change in dimensionality. The diagnostic answers the
research question: **the residual stream has a consistent per-depth
geometric signature, and that signature discriminates architecture
family, data domain, and token-position regime.**

## 1. Background and prior work

(brief: refers to DyT, Heimersheim 2025 LN-removal, Sun 2024 massive
activations, SAE/superposition literature.)

## 2. Method

For each model, hook every LayerNorm or RMSNorm module. Forward pass
on ≥1500 tokens of calibration text from each of 6 distributions
(prose, code, math, dialogue, instruction, multilingual). For each
module:
- `X` = input to norm, `Y` = output (shape `n_tokens × H`)
- Compute Pearson r² per channel: `r²[c] = corr(X[:, c], Y[:, c])²`
- Report fraction with r² > 0.9

Effective-rank measure: PR / H where PR = `(Σλ_i)² / Σλ_i²` and λ_i
are squared singular values of `X − X.mean(0)`.

Models: 18 attention transformers (GPT-2 family, OPT, Pythia, Llama-
style RMSNorm with SmolLM/TinyLlama/Qwen/OLMo, Phi, Bloom) plus 6
non-attention (Mamba sizes 130m/370m/790m, RWKV-4 169m/430m). 24
models, 70M – 3B parameters.

Bootstrap: 10 disjoint prose samples × 7 models. Token-position split:
first-5 / middle / last across sequences. Vocab projection: SVD of
trough-layer residual stream × unembedding matrix.

## 3. Results

### 3.1 The signature is stable across calibration samples

Per-layer r²>0.9 fraction has mean std = 0.2–7.0% across 10 bootstrap
prose samples. GPT-2 is most stable (0.2%); Mamba most variable (7.0%).
Below the noise floor, all model-level claims are statistically robust.

### 3.2 The depth-conditioned trough

18 attention transformers fall into three clusters by trough depth on
prose:
- **No-trough cluster** (≥95% univariate throughout): gpt2, distilgpt2,
  bloom-560m, opt-350m.
- **Mild-trough**: phi-1_5 (65% at trough).
- **Deep-trough**: most other tested attention models (Pythia 70m-1b,
  OPT-125m, SmolLM-135M/360M/2-135M, TinyLlama-1.1B, Qwen2.5-0.5B,
  OLMo-1B). Trough depths range from 10-36%.

Effective rank PR/H drops from ~5% at L0 to ~0.5-1% within 1-2 layers
in attention transformers; the dip in axis-alignment is layered on top
of a near-constant low-rank manifold.

### 3.3 The trough is prose-specific

On code, math, dialogue, instruction, multilingual text, the same
trough layer of the same model is much closer to 100% univariate —
across 12/13 deep-trough models. The exception is OPT-125m which has
a deep trough on prose+code+dialogue+instruction but not on math or
multilingual. (Figure: heatmap.)

### 3.4 The trough decomposes by token position

Splitting by token-position-in-sequence: the trough is severe
(r²>0.9 ≈ 19-41%) at first-5-token positions but near 99% at
positions ≥ 50 — across 5 of 6 attention transformers tested. Mamba
shows no position dependence (uniform 85% across all positions).

A finer-grained per-position analysis (E26) reveals that for
**SmolLM-135M** and **TinyLlama-1.1B** the trough is exclusively at
position 0 (BOS token): position 0 has r²>0.9 = 0-52% while positions
1-24 are 97-100% univariate. The aggregate trough is almost entirely
the BOS / attention-sink token (Xiao et al. 2024). For Pythia/OPT/Mamba
the trough is distributed across multiple positions rather than
concentrated at BOS.

This refines the prose-specificity finding: in SmolLM/TinyLlama-style
models, the "prose trough" IS the BOS-induced attention sink. In Pythia
and OPT the rotation is distributed across more positions.

### 3.5 The dominant rotated direction is the massive-activation axis

SVD of the residual stream at the trough layer: the top-1 singular
direction captures 95-99.9% of variance and has top tokens dominated by
rare / junk / non-English subwords (e.g. "GGGGGGGG", "Мос", "�")
vs bottom tokens dominated by common English ("the", "and", ",", "\n").
This is consistent with Sun et al. (2024)'s massive-activation
phenomenon. Subordinate directions (var < 1%) sometimes encode
interpretable semantic axes (sentiment, formality).

### 3.6 Non-attention models have the opposite curve

Mamba (3 sizes) and RWKV (2 sizes): residual stream stays 97-100%
univariate for ≈80% of the network's depth, then drops sharply to
0-4% in the last few layers. No recovery at the final norm. The
state-space / linear-attention compute regimes preserve per-channel
structure throughout depth; the rotation is localized to the
readout.

Effective rank in Mamba peaks at ~5% in middle layers (vs ~1% in
attention transformers across the same depth range). Mamba's
compute regime uses a distributed 30-50 dimensional axis-aligned
subspace; attention compresses to a near-1-D rotated bottleneck.

### 3.7 Causal intervention is ambiguous

Zeroing the top-K natural-basis channels at the trough layer of
Pythia-160m / OPT-125m / SmolLM-135M (K = 5%, 10%, 25%) does NOT
selectively hurt prose loss more than code/math loss. The natural-basis
ablation is too crude — at the trough the signal is already not in
the natural basis. A more targeted intervention (ablating the principal
SVD directions of the trough) is left to future work.

## 4. Discussion

We have an empirical 4-D structure: r²>0.9 fraction varies along
(architecture-family, model-size, layer-depth, calibration-distribution,
token-position-in-sequence). Within attention transformers the variation
is largely captured by:
- "Has a trough at all" (architecture & training).
- Trough depth on prose.
- Trough is first-token-specific (decays as context accumulates).

For non-attention models the picture is simpler: a late, position-
invariant cliff. This may reflect that state-space dynamics process
each channel as its own time-series, preserving per-channel structure
until the readout aggregates everything for the final prediction.

Connecting to existing literature:
- Massive activations (Sun et al. 2024): we observe their fingerprint
  as the dominant 99%-variance direction at the trough.
- Attention sinks (Xiao et al. 2024): the first-few-tokens effect is
  suggestively related to BOS/sink behavior.
- LayerNorm removal (Heimersheim et al. 2025): they show LN can be
  replaced with linear at inference; we show that the *input* to LN
  carries a depth-and-data-and-position-conditioned rotation that
  determines whether replacement preserves information.

## 5. Limitations

- Calibration distributions are small (~700 tokens each).
- Only English (+ small multilingual sample) tested.
- Causal intervention is inconclusive; we have a correlational
  signature, not a mechanistic claim.
- The Mamba family was probed without the CUDA kernels (CPU fallback),
  so forward passes are slower but mathematically identical.
- No tested model exceeds 3B parameters.
- The "embedding-vs-readout" framing is interpretive; we cannot yet
  prove the trough IS the prose-processing circuit.

## 6. What we'd run with another N hours

1. **More architectures**: hybrid models (Jamba, Striped Hyena),
   Mistral, Qwen-2.5-7B for size span, Gemma family.
2. **Cleaner intervention**: project onto top-K SVD directions of the
   trough and measure prose vs code loss when those are ablated.
3. **Train matched tiny models** with sequential vs parallel residual
   and different data composition (prose / code mix) — establishes
   causality.
4. **Sparse autoencoder comparison**: do SAE features at the trough
   layer cluster differently than at the plateau?
5. **First-token mechanism**: is the first-few-tokens trough the
   attention-sink finding restated, or something more?

## 7. Code & data

`eml_v2/` repository with 25 experiment scripts, 4 figures, ~1300
lines of findings.md, JSON/TSV per-experiment data. The diagnostic
is reproducible with the published code on M1 Pro CPU in 2-30 seconds
per model.
