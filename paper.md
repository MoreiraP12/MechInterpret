# The U-shape of the transformer residual stream is an attention-sink fingerprint, not a content circuit

**Anonymized workshop submission — 2026.**

## Abstract

We introduce a five-line, training-free diagnostic for the residual stream
of any decoder-only sequence model: the fraction of channels for which
the input and output of a `LayerNorm` (or `RMSNorm`) module are related
by a single-channel linear map (per-channel univariate $r^2 > 0.9$).
Across 18 attention transformers and 5 non-attention models (70 M – 3 B
parameters) and 6 calibration distributions, the per-layer signature
is highly stable ($\sigma < 7\%$) yet sharply discriminative.
Attention transformers exhibit a depth-conditioned **U-shape** — high at
the embedding, a mid-network trough, recovery at the readout — that is
**prose-specific** and **BOS-token-specific**: a TinyLlama-1.1B run with
prose calibration has 0 % univariate channels at the BOS position of every
intermediate layer but $\geq$ 95 % everywhere else. Non-attention models
(Mamba, RWKV) show the opposite curve: a long axis-aligned plateau
followed by a late cliff. We then ask whether the U-shape is causally
*load-bearing*. (i) Training a parameter-matched transformer with hard
axis-alignment at the U's endpoint layers **loses** to a slightly smaller
unconstrained baseline (+ 0.12 nats; 8 k steps on TinyStories), so the
U-shape is **not** a useful inductive bias when imposed as architecture.
(ii) Singular-value-direction ablation at the trough shows that the
top-1 SVD direction — which captures $99.0$–$99.9 \%$ of trough-layer
variance — is **removable** with $\Delta\text{loss} < 0.05$ nats on prose,
code, math, and multilingual text. Only the broader rotated subspace
(K = 25) shows selective prose-degradation, and only in distributed-trough
models like Pythia-160m (Δprose = + 0.76 nats, non-BOS positions).
We conclude that the **dominant rotated direction at the trough is the
attention-sink axis** (Xiao et al., 2024; Sun et al., 2024): it dominates
the residual-stream variance but does not encode content. The U-shape
is the *geometric fingerprint* of attention-sink formation, not the
prose-processing circuit.

## 1. Introduction

The transformer residual stream is the central object of modern
interpretability: it is the substrate on which superposition,
sparse features, and circuits are read off. Yet our standard tools
for it are coarse — total norm, principal components, sparse-autoencoder
features — and tend to obscure a basic question: *to what extent does the
residual stream act on each channel separately, and where in depth, data,
and position does this change?*

We propose an extremely cheap, training-free, single-forward-pass
diagnostic that answers this directly. For every `LayerNorm` or
`RMSNorm` module in a decoder-only model, we record the input $X$ and
output $Y$ on a small calibration batch and compute the per-channel
Pearson $r^2$:
$$r^2_c \;=\; \mathrm{corr}\bigl(X_{:,c},\, Y_{:,c}\bigr)^{2}.$$
The fraction $f(\text{layer}) = \frac{1}{H}\sum_c \mathbf{1}[r^2_c > 0.9]$
turns the entire residual stream of a 1 B model into a 20-dimensional
curve in 2–30 seconds on a CPU.

Across 23 models we find that this curve is (i) stable, (ii) richly
discriminative, and (iii) consistent with — but not identical to — a
known phenomenon, the **attention sink** (Xiao et al., 2024). Our
contributions are:

1. **A 5-line residual-stream diagnostic** with $\sigma < 7\%$ across
   calibration samples and seconds-scale runtime.
2. **An empirical U-shape across 18 attention transformers** that is
   prose-specific (heatmap, §3.2) and BOS-localized in
   SmolLM- and TinyLlama-style models (per-position decomposition,
   §3.3).
3. **An opposite-direction "inverted cliff" in Mamba & RWKV**: long
   axis-aligned plateau, sharp late drop, no recovery — a falsifiable
   architectural signature separating attention from state-space and
   linear-attention models (§3.4).
4. **A causal training test (E28)**: a parameter-matched transformer
   that *bakes in* the U-shape via diagonal-convolution at the
   endpoint layers loses to a slightly smaller unconstrained transformer
   by + 0.12 nats. The U-shape is *not* a useful hard inductive bias.
5. **A mechanistic ablation (E29)**: the top-1 SVD direction at the
   trough captures 95–99.9 % of trough-layer variance, yet ablating it
   costs $< 0.05$ nats across all four calibration distributions in
   BOS-localized models — consistent with the attention-sink reading.
   In distributed-trough models, higher-K subspaces show
   *prose-selective* load-bearing.

We position these results between two recent lines of work:
**massive activations** (Sun et al., 2024) and **attention sinks** (Xiao
et al., 2024). Sun et al. document an outlier axis carrying nearly all
trough-layer variance; Xiao et al. document a class of "sink" tokens that
absorb attention mass without semantic content. Our diagnostic gives a
single curve that *predicts where these phenomena will appear* in any
decoder transformer, distinguishes architecture families, and reveals
when the rotated subspace is mechanistically content-bearing versus
purely a sink.

## 2. Method

**Diagnostic.** For each model $\mathcal{M}$ and calibration text $T$:
1. Forward pass on $T$ (1.2–1.5 k tokens).
2. For every `*Norm` module, record paired input $X \in \mathbb{R}^{N \times H}$
   and output $Y \in \mathbb{R}^{N \times H}$.
3. Compute $r^2_c = \mathrm{corr}(X_{:,c}, Y_{:,c})^2$ for each channel.
4. Report $f = \frac{1}{H}\sum_c \mathbf{1}[r^2_c > 0.9]$.

A channel with $r^2_c \approx 1$ means the module acts on that coordinate
as a univariate affine map — equivalently, that coordinate is *axis-aligned*
under the module's transformation. Low $r^2_c$ means non-trivial mixing
across channels, i.e. the action on coordinate $c$ depends on the
others.

**Calibration distributions.** Six distributions of $\sim$700 tokens
each: prose (English literary openings), code (Python and JS), math
(LaTeX theorem-style), dialogue, instruction-tuning style, multilingual.
For position-conditional probing (§3.3) we compute $r^2_c$ separately
on each token-position bucket.

**Models.** 18 attention transformers spanning GPT-2 (124 M),
distilgpt2, OPT (125 M, 350 M), Bloom-560 m, Pythia (70 M – 1 B), Phi-1.5,
SmolLM and SmolLM2 (135 M, 360 M), Qwen2.5-0.5B, TinyLlama-1.1B,
OLMo-1B. Five non-attention models: Mamba (130 M, 370 M, 790 M)
and RWKV-4 (169 M, 430 M).

**Effective rank.** PR/H where $\mathrm{PR} = (\sum \lambda_i)^2 / \sum
\lambda_i^2$ and $\lambda_i$ are squared singular values of $X - \bar X$.
This measures whether the channel-wise non-linearity reflects a true
high-dimensional rotation or a low-rank one.

**SVD-direction ablation (E29).** At the trough layer of each model we
SVD the prose residual stream and project out the top-K right singular
vectors $V_K$ in the forward pass:
$$y' \leftarrow y - \text{mask}(t) \cdot y V_K V_K^\top,$$
where $\text{mask}(t)$ restricts the ablation to position $t = 0$ (BOS),
$t \geq 1$ (non-BOS), or all positions. We measure $\Delta\text{loss}$
versus an unablated baseline on four held-out distributions.

**Causal training (E28).** Three decoder transformer configurations,
trained from scratch on 8 M TinyStories tokens (GPT-2 BPE), 8 k steps,
seq_len 192, bf16, T4 GPU:

|              | $H$ | layers | heads | FF   | axis-aligned layers | non-emb params |
|--------------|----:|-------:|------:|-----:|:-------------------:|---------------:|
| baseline     | 288 |    8   |    6  | 1152 |          —          |   7.98 M       |
| U-aware      | 288 |    8   |    6  | 1152 |  {0, 1, 6, 7}       |   4.02 M       |
| smaller      | 200 |    8   |    4  |  800 |          —          |   3.85 M       |

In the U-aware model, the "axis-aligned" layers replace softmax-attention
with a per-channel causal convolution (no cross-channel mixing); the MLP
is also diagonalized. This bakes in the U-shape as a hard architectural
constraint at the endpoints, where attention transformers naturally show
high $r^2_c > 0.9$.

## 3. Results

### 3.1 The signature is stable

Per-layer $f$ has mean $\sigma = 0.2$–$7.0\%$ across 10 bootstrap prose
samples (24 models tested). GPT-2 is most stable ($\sigma = 0.2\%$),
Mamba most variable ($7.0\%$). All architectural and per-distribution
claims below are well above this noise floor.

### 3.2 The U-shape

**Figure 1** shows $f$ as a function of relative depth for six representative
attention transformers (left) and four non-attention models (right) on
prose calibration. Attention transformers cluster into three groups:

- **No-trough**: GPT-2, distilgpt2, OPT-350m, Bloom-560m, Phi-1.5.
  Stay at $f \geq 95\%$ everywhere — these models compute almost
  entirely in the natural basis.
- **Deep-trough**: Pythia (all sizes), OPT-125m, SmolLM/SmolLM2 (135 M),
  TinyLlama-1.1B, Qwen2.5-0.5B, OLMo-1B. Drop to $f = 10$–$40\%$ at
  mid-network and recover toward the readout.
- **Mild-trough**: a few intermediate models.

**Figure 2** is a model $\times$ distribution heatmap of *trough depth*
(min $f$ across layers). The first column (prose) is consistently the
darkest. On code, math, multilingual, dialogue, instruction, the same
trough layer of the same model is often 40–90 percentage points higher.
A canonical example is Pythia-160m: prose trough at $f = 16\%$, code
at $f = 83\%$. *The U-shape is prose-specific.*

Effective rank (Appendix Fig. A1) drops from PR/H $\approx 5\%$ at $L_0$
to $\approx 0.5$–$1\%$ within 1–2 layers in attention transformers and
stays uniformly low along depth. The trough is therefore a *rotation*
of a near-constant-rank manifold, not a change in dimensionality.

### 3.3 The trough is BOS-localized in many models

Splitting $f$ by token-position-in-sequence (**Figure 3**):

- **TinyLlama-1.1B** at the trough layer has $f = 0\%$ at the BOS
  position and $f \in [82\%, 99\%]$ at every other position — a
  *complete* BOS sink.
- **SmolLM-135M** has $f = 52\%$ at BOS and $f \geq 97\%$ elsewhere — a
  partial BOS rotation.
- **Pythia-160m** has $f = 97\%$ at BOS but several non-BOS positions in
  the $20$–$50\%$ range — distributed pattern.
- **OPT-125m** has BOTH a BOS rotation ($f = 0\%$) and a distributed
  pattern.

Mamba shows no position-dependence (uniform $f = 0$–$5\%$ at the cliff).
*The U-shape in some attention transformers reduces almost entirely to a
BOS-position phenomenon.*

### 3.4 Mamba and RWKV: inverted cliff

State-space (Mamba) and linear-attention (RWKV) models exhibit the
*opposite* curve (**Figure 1**, right). $f \geq 97\%$ along most of the
network, then a sharp drop to $f < 5\%$ in the final 10–20 % of depth
with no recovery. The state-space / linear-attention compute regime
preserves per-channel structure throughout depth; the rotation is
localized to the readout.

### 3.5 The trough is the attention-sink axis

At the trough layer of each model we SVD the residual stream
(**Figure 4a**). The top-1 singular direction captures 94.7 %
(Pythia-160m), 99.3 % (OPT-125m), 99.9 % (SmolLM-135M, SmolLM2-135M),
and 99.6 % (TinyLlama-1.1B) of trough-layer variance.

Projecting this direction onto the unembedding (**Figure 4b**) yields
top-loading tokens that are rare junk subwords (`GGGGGGGG`, `Мос`,
`�`, `Discogs`, `casters`) versus bottom-loading tokens that are
extremely common (`,`, `.`, ` the`, `\n`, `(`). This matches
the "massive activation" phenomenon of Sun et al. (2024) and is
consistent with the attention-sink reading of Xiao et al. (2024):
the trough is dominated by a single direction that absorbs attention
mass at semantically null tokens.

### 3.6 Hard U-prior fails (E28)

If the U-shape encoded a useful inductive bias, a transformer that
*bakes in* axis-alignment at the U's endpoint layers should match or
beat an unconstrained transformer of similar capacity. **Figure 5**
shows the result of training all three configurations from scratch on
TinyStories.

- baseline (full attention everywhere; 7.98 M non-emb params):
  final val loss **2.027 nats**.
- U-aware (diagonal-conv at layers {0, 1, 6, 7}; 4.02 M non-emb):
  final val loss **2.236 nats**.
- smaller (full attention everywhere; 3.85 M non-emb):
  final val loss **2.116 nats**.

The U-aware model has $+4\%$ more non-emb parameters than the smaller
baseline yet finishes $+0.12$ nats *worse*. We replicated this with a
local M1 CPU pilot (628 k baseline, char-level): U-aware loses to
smaller-baseline by $+0.18$ nats. The U-shape, when imposed as a hard
constraint on the network's architecture, is harmful.

### 3.7 Mechanistic ablation: top-1 is removable; higher-K is mixed (E29)

The hard-prior negative is consistent with two opposing stories: the
U-shape is *epiphenomenal* (no causal role) or *load-bearing but
expressible only as a learned soft rotation*, not a hard architectural
prior. We disambiguate by SVD-direction ablation at the trough layer
(**Figure 6**).

For each model, we project out the top-K SVD directions of the trough-layer
prose residual stream in the forward pass, restricted to one of
{all positions, BOS only, non-BOS positions}, and measure the
cross-entropy loss change on prose, code, math, multilingual.

**Top-1 ablation (K = 1).** Despite the top-1 direction capturing
99.0–99.9 % of trough-layer variance, ablating it changes per-token
loss by at most $\pm 0.05$ nats across all four distributions in the
three BOS-localized models (SmolLM-135M, SmolLM2-135M, OPT-125m).
*A near-constant direction explaining $\geq 99\%$ of trough variance
contributes essentially nothing to language-modeling loss.*
In SmolLM-135M, BOS-only ablation is indistinguishable from
all-position ablation ($+ 0.031$ vs $+ 0.031$ nats on prose), confirming
that the top-1 component lives at position 0.

**Higher-K ablation (K = 25).** In *distributed-trough* models the
broader rotated subspace IS load-bearing. Pythia-160m K = 25, non-BOS
positions: $\Delta\text{prose} = + 0.76$ nats versus $\Delta\text{code}
= + 0.25$, $\Delta\text{math} = + 0.33$ — a 3 $\times$ prose-selective
degradation. OPT-125m shows distribution-selective degradation that
peaks on *multilingual* rather than prose (Δmulti = +0.20 vs Δprose =
+0.06 at K = 25 non-BOS).

**Reading.** The trough rotation has (at least) two components:
- The top-1 direction is a *sink*: it dominates variance, locates at
  BOS in many models, and is causally inert for content prediction.
- The next $\sim 20$ directions can encode distribution-selective
  computation, but only in *distributed-trough* models where they are
  not dominated by the sink.

## 4. Related work

**Attention sinks** (Xiao et al., 2024) document tokens that absorb
attention mass without semantic content; **StreamingLLM** uses this to
keep BOS tokens during eviction. **Massive activations** (Sun et al.,
2024) show that one or two coordinates dominate residual-stream norm
post-trough and are necessary for stable performance. **LayerNorm
removal** (Heimersheim et al., 2025) shows that LN can be replaced with
a linear operation at inference; our $r^2_c$ measures *when* that
replacement preserves information (high $r^2_c$) vs when it cannot
(low $r^2_c$ — exactly when LN is computing a non-trivial rotation).
**Dynamic Tanh** (Zhu et al., 2024) explores a similar substitution at
training time. **Superposition** (Elhage et al., 2022) and the
**SAE** literature (Cunningham et al., 2023; Bricken et al., 2023)
treat the residual stream as a low-rank manifold encoding many sparse
features; our diagnostic complements these by tracking the
*coordinate-alignment* of that manifold along depth.

Compared to these, our contribution is methodological: a fast curve that
puts massive activations, attention sinks, and the natural-vs-rotated-basis
question on the same axis, and reveals which features each architecture
family routes through each layer.

## 5. Discussion

**Why does the U-shape exist?** The pattern we observe is consistent
with the following sequence: (i) Token embedding is nearly axis-aligned
(high $r^2_c$ at $L_0$). (ii) Early attention layers build up the
attention sink at BOS, producing a single dominant rotated direction.
(iii) Intermediate layers either keep computation in this rotated
basis (distributed-trough) or push the sink into a position-localized
single direction (BOS-localized). (iv) The final norm and unembedding
project back toward a near-axis-aligned readout (high $r^2_c$ at the
last layer). Non-attention models do not form sinks (no global pooling
mechanism) and the rotation is localized to the final readout.

**Why does hard U-prior fail?** A diagonal-conv layer cannot form
the attention sink. Without the sink the rest of the network has no
"trash bin" for attention mass, and the model must spend capacity
elsewhere. The negative E28 result is thus a *specific* falsification:
the U-shape is not a content circuit you can hard-code, because
its primary role is sink-formation, which requires attention.

**Why is K=25 prose-selective only in distributed models?**
BOS-localized models (SmolLM, TinyLlama) concentrate the entire
rotation in one direction; the rest of the residual stream is
already axis-aligned, so further K-directional ablation is hitting
near-zero variance. Distributed models (Pythia, OPT) spread the
rotation across $\sim 10$–$30$ directions, some of which are
*content-bearing* (loss-sensitive) and *prose-selective*. The
diagnostic separates "models that have a sink" from "models that
also have a content circuit in the rotated basis."

## 6. Limitations

- **Calibration is small** ($\sim$700 tokens per distribution).
- **English dominant** with a small multilingual sample.
- **No model exceeds 3 B parameters.**
- **Local intervention only.** Our ablations zero a fixed direction
  on the forward pass; they do not capture how the model would
  adapt under fine-tuning to a sink-less regime.
- **Soft U-prior untested.** E28 imposes axis-alignment as a hard
  architectural constraint. A *soft* regularizer toward axis-alignment
  might behave differently and is left to future work.

## 7. Conclusion

A two-line probe of the transformer residual stream reveals a
depth-conditioned U-shape that is robust to calibration sample,
discriminative across architecture family / data type / token-position,
and tightly connected to attention sinks and massive activations.
The shape is *not* a useful inductive bias when imposed as a hard
architectural prior, and its dominant rotated direction can be ablated
with near-zero impact on language-modeling loss. The U-shape is a
geometric fingerprint of sink-formation, not the content circuit. A
broader rotated subspace beyond the sink is content-bearing in
distributed-trough models — which suggests a clean follow-up:
SVD-direction soft regularization during training.

## Code and reproducibility

Single-file reference implementation in $\sim 60$ lines of PyTorch.
Diagnostic runtime: 2–30 s per model on Apple M1 CPU (1–3 B params).
Full repository with 30+ experiment scripts, 6 figures, ablation
JSONs, training logs at the anonymized URL provided.

## References (informal)

- **Xiao, Tian, Chen, Han, 2024.** *Efficient Streaming Language Models with Attention Sinks.* ICLR 2024.
- **Sun, Chen, Wang, Liu, Kolter, 2024.** *Massive Activations in Large Language Models.* COLM 2024.
- **Heimersheim, Janiak, Belrose, Mendel, Bricken, 2025.** *LayerNorm Removal in Transformers.* (preprint).
- **Elhage et al., 2022.** *Toy Models of Superposition.* Anthropic.
- **Cunningham, Ewart, Riggs, Huben, Sharkey, 2023.** *Sparse Autoencoders Find Highly Interpretable Features in Language Models.*
- **Bricken et al., 2023.** *Towards Monosemanticity.* Anthropic.
- **Zhu, He, He, Han, 2024.** *Transformers Without Normalization.* (DyT, preprint).
