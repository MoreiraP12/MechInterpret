**Snapping Learned Subcircuits to Closed-Form Symbolic Structure**

*A research proposal for symbolic recovery of elementary functions inside trained neural networks*

Several recent results suggest that trained neural networks frequently reinvent named mathematical functions internally. Meta's *Dynamic Tanh* (DyT, 2025\) showed that LayerNorm produces tanh-like input-output mappings — the network was learning to imitate tanh through statistics-based machinery, and the explicit function works as a drop-in replacement. Nanda et al.'s grokking work showed that a transformer learning modular addition implements the operation via a discrete Fourier transform — its weight matrices were imitating sines and cosines. Rotary position embeddings (RoPE) outperform learned positional embeddings precisely because they bake in the trigonometric structure the network was otherwise trying to approximate. Kolmogorov-Arnold Networks (KAN, 2024\) replace MLP weights with learnable univariate functions on the same premise: standard MLPs are awkwardly imitating compositions of simple functions.

Odrzywołek's 2026 result — that eml(x, y) \= exp(x) − ln(y) with the constant 1 generates every elementary function as a binary tree of identical nodes — provides, for the first time, a **complete** and **gradient-trainable** symbolic basis for this function class. Combined with a snapping procedure that pushes continuous parameters onto vertices of a simplex, it suggests a new flavor of mechanistic interpretability: not "this circuit *looks* Fourier-like" but "this circuit *is* exactly cos(Wx \+ b), here is the proof tree."

Prior internal work (autoresearch P1/P2, 2026\) made substantial progress on training EML-style trees on the Feynman symbolic regression suite but did not directly probe symbolic recovery in the LLM setting. This proposal builds on those findings — both the wins and the documented dead ends — to scope a project narrowly enough to be tractable, while targeting an interpretability deliverable that nothing currently available provides.

**Can we identify subcircuits inside small trained language models whose computation is exactly an elementary function, and recover that function in closed symbolic form?**

This is a deliberately narrow framing of a much larger interpretability ambition. We are not proposing to interpret whole models, attention mechanisms, or language behavior. We are proposing to identify the subset of learned computation that is genuinely elementary, and to extract closed-form descriptions of those pieces with mathematical certainty — and, just as importantly, to *reliably report failure* when no elementary form fits, since a confirmed negative result is itself a meaningful interpretability claim.

**Strong success:** we produce a tool that, given a localized subcircuit (that we already know is for example tanh), returns either (a) a closed-form elementary expression or (b) a principled "this is not elementary at depth ≤ 4" verdict. 

**Moderate success:** the tool works on hand-built subcircuits but coverage on real localized subcircuits is low (say, \< 20%). The headline becomes "this fraction of MLP subcircuits in small models are exactly elementary; here is the structural characterization of the rest." The negative-result regime is itself a contribution.

   
