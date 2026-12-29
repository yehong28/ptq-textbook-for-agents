# Constructive State Abstraction and Finite Identification in Autoregressive Transformers
Coverage | Paper: archived extracted text pp. 1–38 of 38 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=RAULpdQ0Km) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=RAULpdQ0Km&noteId=wTbkGEF5RU)

## Which future computations must a compressed state support?

Two caches can return exactly the same attention output for **every** query today yet disagree tomorrow. Add the same offset to every stored key. Both numerator and denominator acquire the same factor. Now append a new, unshifted key. Its weight relative to the historical block can change. [Appendix G.3](https://openreview.net/pdf?id=RAULpdQ0Km#page=23) gives the concrete counterexample that would have made the purpose of this paper easier to see.

[Sections 2–3](https://openreview.net/pdf?id=RAULpdQ0Km#page=2) specify a fixed pre-normalized decoder with real arithmetic and unrestricted internal states at token entry. Slots cannot be addressed individually, evicted or masked separately. Under these rules, equal keys can be collapsed exactly by keeping each distinct key, its multiplicity and the sum of value coordinates visible to at least one head. The decoder also keeps coordinates along all effective residual reads and writes. The remaining centered component keeps its orientation between resets and contributes only its squared norm to normalization. [Theorem 1](https://openreview.net/pdf?id=RAULpdQ0Km#page=4) gives closed updates. Arbitrary translations outside that retained span would break this argument.

[Theorem 3](https://openreview.net/pdf?id=RAULpdQ0Km#page=5) proves necessity with much stronger access than ordinary inference. Bypass branches, translate the residual, isolate a head, replace its query and control the appended entry on fresh copies. Even a rank-one nonconstant terminal readout suffices. A fixed pair of tokens gives repeated probability ratios revealing residual scales and coordinates. Contrasting two values inserted at the same zero key separates the denominator from the numerator. [Appendix C](https://openreview.net/pdf?id=RAULpdQ0Km#page=15) recovers grouped keys and sums from exponential moments. The identification grid can exceed a trillion queries. [Corollary 5](https://openreview.net/pdf?id=RAULpdQ0Km#page=6) permits projecting keys when **every** executed query stays in a subspace. Restricting only the probes would leave a hole.

[Theorems 6–8](https://openreview.net/pdf?id=RAULpdQ0Km#page=6) concern continuous or affine encoders on open neighborhoods with fixed key multiplicities. The local first-order error for the prescribed vector of observations depends on the first discarded singular value. Its units depend on the observation library. [Appendix H.4](https://openreview.net/pdf?id=RAULpdQ0Km#page=25) even constructs a full-span example where one scalar suffices for native generation. These are different notions of necessity.

## What the experiments establish

[Tables 1–3](https://openreview.net/pdf?id=RAULpdQ0Km#page=8) and [Appendix I](https://openreview.net/pdf?id=RAULpdQ0Km#page=26) find full numerical read–write spans and full observable value rank in 416 groups. With two cached tokens, roughly 15–17% of directions account for 90% of squared sensitivity in a smaller probe family. This establishes neither storage savings nor a task-accuracy fraction. [Table 5](https://openreview.net/pdf?id=RAULpdQ0Km#page=30) shows the price of numerical inversion. At four entries the FP64 synthetic fixed-pair inverse succeeds in 216/240 noiseless conditions and 0/240 with log-ratio noise of standard deviation 10⁻⁸.

The [quantized Mistral test](https://openreview.net/pdf?id=RAULpdQ0Km#page=32) asks another question entirely. On generated logic problems, four heads affect selected contrasts yet ablating them improves pairwise accuracy by 9.896 points. [Tables 14–16](https://openreview.net/pdf?id=RAULpdQ0Km#page=36) show that 58 of 125 edits matching the measured scalar exactly change the answer score. A causally active scalar fails as a sufficient statistic on those states. The scalar is an FP32 calculation on FP16 activations. Neither equality of an ideal real projection nor failure of the full state theorem follows.

## What the reviewers could and could not judge

[gznf](https://openreview.net/forum?id=RAULpdQ0Km&noteId=9mMDr38Ddf) questioned the utility of near-full dimensionality and asked about steering. The relevant implication is a sufficiency test for a proposed steering statistic. The result does not identify a semantic direction. [innV](https://openreview.net/forum?id=RAULpdQ0Km&noteId=Yc5Itxr5Nv) asked what the two-token experiments recover and for visual comparisons. The same token pair is measured many times under different controls. Equal probabilities for that pair in one native pass would be insufficient.

[oisT](https://openreview.net/forum?id=RAULpdQ0Km&noteId=k3XvLD7pmS) questioned the abstract's unexplained normalization, grouping and rank-one details and requested a lay summary and positioning against causal abstraction. They suspected LLM-led writing and asked authors to draft independently, allowing translation. [Page 10](https://openreview.net/pdf?id=RAULpdQ0Km#page=10) declares assistance with writing, literature discovery and proof checking. That disclosure cannot establish the stronger allegation. No rebuttal is archived. The [chair](https://openreview.net/forum?id=RAULpdQ0Km&noteId=l2N7V0SQqe) rejects for unclear significance and exposition. The reviews offer no mathematical counterexample.

## Textbook consequence

Use a prefix-extension test for proposed KV equivalences. Match current attention outputs, then append independently varied entries and measure both the change in old attention mass and divergence of later output distributions. Exact sufficiency under all internal interventions sets a much stronger target than approximate preservation over reachable prompts.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [gznf](https://openreview.net/forum?id=RAULpdQ0Km&noteId=9mMDr38Ddf) | 60 | mixed | Connects the strict controls and full dimensions to usefulness and steering. Explicitly leaves proof verification open and overstates how much native inference needs. |
| [innV](https://openreview.net/forum?id=RAULpdQ0Km&noteId=Yc5Itxr5Nv) | 50 | unclear | Recognizes the update and recovery questions but confuses repeated ratio observations with agreement of token representations. Requests explanation without testing a result. |
| [oisT](https://openreview.net/forum?id=RAULpdQ0Km&noteId=k3XvLD7pmS) | 60 | mixed | Checks the abstract against the conclusion and asks what grouping and rank-one recovery achieve. The LLM allegation and translation request concern the authors. No technical assessment of the proof follows. |

<!-- checked pages=1-38 reviews=all discussion=all -->
