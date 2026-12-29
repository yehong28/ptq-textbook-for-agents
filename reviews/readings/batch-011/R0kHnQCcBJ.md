# From Hidden States to Probability Measures: Measuring Quantization-Induced Deformation in Large Language Models
Coverage | Paper: archived extracted text pp. 1–18 of 18 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=R0kHnQCcBJ) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=R0kHnQCcBJ&noteId=GD02bfl9nt)

## Which difference does a diagnostic detect?

[Sections 3.1–3.3](https://openreview.net/pdf?id=R0kHnQCcBJ#page=3) ask where probability moves when a checkpoint is quantized. A common observed prefix makes attention rows and next-token distributions comparable before generated histories diverge. Perplexity scores the realized continuation. Directed KL compares probability allocated across alternatives. For attention, cumulative differences across ordered key positions yield the Wasserstein-1 distance, divided by valid length. Moving the same mass farther costs more. Yet a move between positions with identical value vectors could leave the head output unchanged. Position alone cannot tell which displacement is harmful.

At the output, [Appendix A.4](https://openreview.net/pdf?id=R0kHnQCcBJ#page=11) restricts both distributions to the union of their top 64 tokens, renormalizes and uses Euclidean distances in the unnormalized input embedding table. It subtracts self-costs using transport costs of regularized plans, clips at zero and takes a square root. The statistic excludes the tail and differs from full-objective Sinkhorn divergence. Three solves of 300 iterations at each prefix buy little extra severity resolution in the reported comparison. [Appendix A.7](https://openreview.net/pdf?id=R0kHnQCcBJ#page=13) supplies another important distinction. The chain rule for path KL averages conditional KL over full-precision **rollout** prefixes. Substituting fixed dataset prefixes changes the estimand.

## Why significance and usefulness diverge

[Sections 4.1–4.4](https://openreview.net/pdf?id=R0kHnQCcBJ#page=5) use data-free optimum-quanto on Qwen3-4B, Mistral-7B and Llama-3.2-3B with 300 IFBench and 2,891 WikiText documents. [Appendix B](https://openreview.net/pdf?id=R0kHnQCcBJ#page=14) pairs documents within model and domain and applies Holm adjustment separately for each diagnostic. Attention is summed over heads and layers and normalized by token count. Absolute magnitudes across architectures can therefore reflect the number of terms. The perplexity statistic is a mean of document ratios.

- [Table 1](https://openreview.net/pdf?id=R0kHnQCcBJ#page=6) separates INT8 and FP8 weights-only in all six pairs by both attention metrics, with INT8 closer to full precision. Output KL already distinguishes all six, with one reversed ordering on Qwen WikiText. Output transport also has six consistent directions. Perplexity distinguishes three of six but detects ten of twelve stronger INT4 contrasts. More consistent direction does not supply ground truth for relative quality.
- [Tables 2–3](https://openreview.net/pdf?id=R0kHnQCcBJ#page=7) reverse the attention ordering when activations are also quantized. WikiText INT8/FP8 attention KL reaches 345.75 on Llama. The FP8 peak is terminal on Mistral and mid-network on Llama. A scale-setting failure can produce spectacular separation on both metrics.
- [Tables A2–A4](https://openreview.net/pdf?id=R0kHnQCcBJ#page=15) show ten significant downstream correlations across fifteen settings and none after correction within nine weights-only settings. Descriptively, weights-only attention W1 correlates 0.783 with any answer flip and 0.150 with net accuracy loss. A corrected answer and a newly wrong answer both count toward instability. Only five of ninety one-sided item tests survive, all INT8 with activations on HellaSwag, with AUC 0.562–0.598. No attention KL test survives. Sample size also shrinks in the restricted analysis.

## What the reviewers demand

[5z9C](https://openreview.net/forum?id=R0kHnQCcBJ&noteId=QecGRgqpLA) recognizes sensitivity to local effects but asks for a concrete failure missed by outputs, an interpretable introduction to W1 and evidence of downstream value. [cvnA](https://openreview.net/forum?id=R0kHnQCcBJ&noteId=Dv2VXXl94Q) credits prefix control but identifies prior attention-map and output distillation losses, asks for an intervention and flags that Quanto activation scales need calibration. [LD4E](https://openreview.net/forum?id=R0kHnQCcBJ&noteId=QoDV9ozLDT) challenges the scope and exposition, asks for GPTQ, AWQ, SmoothQuant and broader bit widths, and proposes measuring how cheaply a meaningful difference can be detected. [The chair](https://openreview.net/forum?id=R0kHnQCcBJ&noteId=adJuMb6t5G) mentions rebuttal clarification of downstream correlations, but there is no archived author reply. Missing calibrated activation controls and insufficient incremental value remain decisive.

**Textbook experiment.** Repeat the reversal with held-out calibration and log saturation by layer. Then, for models matched on output KL, let each diagnostic choose an equal-cost set of heads for precision restoration. Compare reductions in harmful flips, beneficial flips lost, and net accuracy on unseen documents against random selection and value-weighted head-output error. Plot decision quality against calibration tokens and elapsed profiling time. This would test whether observing where attention moved actually buys a better intervention.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [5z9C](https://openreview.net/forum?id=R0kHnQCcBJ&noteId=QecGRgqpLA) | 60 | substantive | Asks for an output-invisible failure to justify intermediate sensitivity. No independent instance supplied. |
| [cvnA](https://openreview.net/forum?id=R0kHnQCcBJ&noteId=Dv2VXXl94Q) | 70 | substantive | Distinguishes nearby distillation objectives and checks how actual activation quantization affects the proposed intervention. |
| [LD4E](https://openreview.net/forum?id=R0kHnQCcBJ&noteId=QoDV9ozLDT) | 60 | mixed | The cost of measuring a useful signal is relevant. Some concerns address exposition and generic method breadth. |

<!-- checked pages=1-18 reviews=all discussion=all -->
