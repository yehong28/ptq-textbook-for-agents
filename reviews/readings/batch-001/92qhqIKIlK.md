# HeRo-Q — A General Framework for Stable Low Bit Quantization via Hessian Conditioning

Coverage | Paper: pp. 1–31 of 31 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 14 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=92qhqIKIlK#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=92qhqIKIlK) · [Chair](https://openreview.net/forum?id=92qhqIKIlK&noteId=zhhj0QpCJj) · [Reject](https://openreview.net/forum?id=92qhqIKIlK&noteId=pBa2aaLGCQ)

## A better bound can leave the quantized model unchanged

Suppose we change the units of a weight vector. The local curvature can fall by a factor of four while a rounding error in the new units doubles. The product of curvature and squared error stays fixed. This was [CoaR’s objection](https://openreview.net/forum?id=92qhqIKIlK&noteId=CksWs6o2fl) to the central motivation. It explains why a shorter tail of eigenvalues in Figure 3 (p. 8) leaves open the question of practical benefit.

HeRo-Q uses a distinct scale per channel derived from a power of its calibration activation energy. Under the normalized diagonal proxy of Theorem 2, the largest entry becomes its original value raised to one minus the power parameter α. An orthogonal rotation preserves those eigenvalues but can change which values round, hence how the error aligns with sensitive directions. A full Gram matrix only gives non-expansion in general under the stipulated normalization (pp. 4, 16–18). Algorithm 1 selects α by actual layer reconstruction. At compatible interfaces the rotation is learned, elsewhere constrained, sometimes to the identity. Activation quantization stays off during selection even for W4A4 deployment (pp. 5, 22–24).

The [rebuttal derivation](https://openreview.net/forum?id=92qhqIKIlK&noteId=E0yZ3qw6jF) bounds both factors together for a diagonal proxy and symmetric nearest rounding. The bound improves monotonically. The practical GPTQ backend uses asymmetric groups, and even observed W4A16 perplexity rises from 6.47 at α = 0.3 to 7.50 at 0.8 on Llama-3.1-8B (Table 4, p. 9).

## Distinguishing scaling from the opportunity to search

CoaR also wanted the precise SmoothQuant and SpinQuant composition and a fair chance for QuIP’s scale rule. The [authors](https://openreview.net/forum?id=92qhqIKIlK&noteId=QsyEbfWCtT) confirm rotation readaptation for the former. Table 18 (p. 28) matches GPTQ and rotation optimization but leaves a search advantage. The [new within-QuIP comparison](https://openreview.net/forum?id=92qhqIKIlK&noteId=QsyEbfWCtT) lets both rules search. On Llama-3.2-1B, dropping weight energy from the fixed formula slightly worsens perplexity from 15.50 to 15.63. With tuning the ordering flips, 15.30 versus 14.88. A [later reminder](https://openreview.net/forum?id=92qhqIKIlK&noteId=157SGct3AV) cites the earlier, less discriminating control.

[YeU5](https://openreview.net/forum?id=92qhqIKIlK&noteId=5u89w0keag) asked for accessible motivation and figure explanations and [accepted](https://openreview.net/forum?id=92qhqIKIlK&noteId=GCWmRhYRiw) the [description of equal-length perturbations](https://openreview.net/forum?id=92qhqIKIlK&noteId=YdtFCzGddl).

[KN6t](https://openreview.net/forum?id=92qhqIKIlK&noteId=ZktEBI1HZP) requested activation-quantized ablations, recent competitors, online rotation timings, uncertainty, harder reasoning and working code. The [extended comparisons](https://openreview.net/forum?id=92qhqIKIlK&noteId=xlfCX9e1fy) show W4A4 perplexity falling from 14.66 with rotation alone to 10.29 on Llama-3.1-8B. The [other reply](https://openreview.net/forum?id=92qhqIKIlK&noteId=QvKej7n83C) adds reasoning results and reports an appendix update. Its symmetric W4A8 timing description differs from pp. 22–23 and misses the requested W4A16 deployment.

## Count independent quantizations

[KN6t followed up](https://openreview.net/forum?id=92qhqIKIlK&noteId=VM7t2cNZKZ) on that mismatch, identical means, and the AIME protocol. The [clarification](https://openreview.net/forum?id=92qhqIKIlK&noteId=ajJFWgrVNy) reports 64 samples per AIME 2025 problem estimating pass@1 and 0.44–0.89% lower W4A16 throughput with the online transform. Crucially, 15 paired wins against QTIP on MMLU and GSM8K came from **three independent checkpoints per method evaluated five times each**. The speed comparison uses a different model and precision from those wins.

The [chair](https://openreview.net/forum?id=92qhqIKIlK&noteId=zhhj0QpCJj) credited the additions but recommended rejection on contribution, theoretical reach and unresolved reliability. To estimate robustness across calibration draws, show the three checkpoint-level differences separately. Repeated measurements within a checkpoint can estimate evaluation noise. They cannot supply twelve additional calibration draws.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [KN6t](https://openreview.net/forum?id=92qhqIKIlK&noteId=ZktEBI1HZP) | 80 | substantive | Tracks the activation precision mismatch and returns to the exact throughput table when the answer addresses a different point. Separates that issue from stronger baseline gains. |
| [YeU5](https://openreview.net/forum?id=92qhqIKIlK&noteId=5u89w0keag) | 50 | mixed | Locates a figure-caption disconnect and requests accessible motivation. Acceptance of the explanation gives little insight into technical verification. |
| [CoaR](https://openreview.net/forum?id=92qhqIKIlK&noteId=CksWs6o2fl) | 70 | substantive | Constructs an inverse rescaling of eigenvalue and perturbation size that leaves the bound unchanged. A useful counterexample to the interpretation. |

<!-- checked pages=1-31 reviews=all discussion=all -->
