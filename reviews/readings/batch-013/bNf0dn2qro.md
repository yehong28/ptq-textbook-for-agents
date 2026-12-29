# The Blind Spot of Post-Training Quantization in Mixture-of-Experts Models

Coverage | Paper: pp. 1–36 of 36 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 7 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=bNf0dn2qro#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=bNf0dn2qro) · [Chair](https://openreview.net/forum?id=bNf0dn2qro&noteId=AjyEvrlZyC) · [Reject](https://openreview.net/forum?id=bNf0dn2qro&noteId=61VR7R6nHD)

## Which deviation would disappear if expert choices stayed fixed?

Top-k routing makes a small score error potentially expensive. A token near a boundary can exchange experts with similar gate scores but quite different outputs. To measure this effect, run the quantized model freely and again with the original model's expert indices imposed, recomputing gate weights from quantized scores. Subtract the second run's distance from the original from the first run's distance. The difference R depends on both the intervention and the distance. For squared error it contains a cross term with existing error (pp. 4, 21). The ratio m to free-run deviation can even be negative.

With fixed inputs and a single quantized router, a smooth response gives squared error of order ε² for relative weight perturbation ε. A nonvanishing density of small margins can put a fraction of order ε across a boundary, each with a finite output jump. The measured exponents over 7–12 bits are near two and one, respectively (pp. 29–32, Tables 26–30). Both errors shrink as precision rises. The slower one takes a larger share. At two bits even counting how many experts change misses how much their contributions differ (pp. 33–34). Quantizing only attention can also move routing through its inputs (Table 35, p. 35).

## Three objections to a useful measurement

[RHcp](https://openreview.net/forum?id=bNf0dn2qro&noteId=cRWBbASh6k) asks when the decomposition would change a decision already supported by total KL, accuracy and cost. The [authors](https://openreview.net/forum?id=bNf0dn2qro&noteId=UGDitbWh41) prioritize task accuracy and efficiency. They introduce a second intervention, R_gate, restoring both indices and gate values. For two released checkpoints with similar KL, 28% versus 56% of deviation disappears under this intervention. The larger share identifies a case where router restoration reduces KL by 34% with accuracy essentially unchanged. The [reviewer](https://openreview.net/forum?id=bNf0dn2qro&noteId=w0eEutaiiw) retains a novelty objection. The [authors](https://openreview.net/forum?id=bNf0dn2qro&noteId=PCykkffIoe) acknowledge the distinction.

[JfR8](https://openreview.net/forum?id=bNf0dn2qro&noteId=aZrUG46GYg) identifies previous restoration experiments (see Table 14, p. 22), close tracking by switch counts within a model at high precision and the small effect of changing rounding at fixed reconstruction error. The [reply](https://openreview.net/forum?id=bNf0dn2qro&noteId=g2gHncATEL) reports different deviations even for similar switch rates across models, broader quantizers and better held-out precision extrapolation from two terms. Full-model exponents differ from the clean layer result. The [follow-up](https://openreview.net/forum?id=bNf0dn2qro&noteId=PblGqB1yNr) credits broader evidence but questions originality. The [authors confirm](https://openreview.net/forum?id=bNf0dn2qro&noteId=a91BvOgCx0) both the intervention and the AWQ fix below were known.

[AeRw](https://openreview.net/forum?id=bNf0dn2qro&noteId=gkeGCnke8P) presses on adaptive training, accumulated errors, total variation, overhead and the possibility that changed routing helps. The [reply](https://openreview.net/forum?id=bNf0dn2qro&noteId=z3sEShJKtP) reports an extra forward pass per freeze, a numerical floor for small total variation contrasts, and trained OLMoE routing that beats forced routing on WikiText-2 and loses on C4. The [reviewer](https://openreview.net/forum?id=bNf0dn2qro&noteId=rdEgzcgAol) remains unconvinced about predictability and the [authors](https://openreview.net/forum?id=bNf0dn2qro&noteId=O87s2HtecR) leave that open.

## Follow the change of instrument

Of 154 changed Qwen3 answers at eight bits, 30 turn correct, 30 turn incorrect and 94 switch between wrong answers (Table 18, p. 26). The separate released-checkpoint experiment on pp. 14–16 has parsing losses. The [general response](https://openreview.net/forum?id=bNf0dn2qro&noteId=mdpS7fIRCj) replaces its +0.65 point accuracy estimate with +0.85 by option scoring and +0.15 over five benchmarks, both intervals crossing zero. The strongest new cases involve incorrect AWQ input scaling with intact router weights. Correcting the mismatch reportedly recovers 2.35 and 2.70 points. These results come from the discussion. They rely on R_gate where index-only R misses much of the problem.

The [chair](https://openreview.net/forum?id=bNf0dn2qro&noteId=AjyEvrlZyC) cites limited novelty and inconsistent actionability in the [rejection](https://openreview.net/forum?id=bNf0dn2qro&noteId=61VR7R6nHD). A decisive next study would conceal fault types and rank repairs prospectively against simple scale checks and total KL, scoring both diagnostic success and task gain. A statistic that locates a known error may still be useful even when it cannot rank intact models by accuracy.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [RHcp](https://openreview.net/forum?id=bNf0dn2qro&noteId=cRWBbASh6k) | 70 | substantive | Asks which decision changes after adding the decomposition to cost, task accuracy and total KL. Revisits the answer. |
| [JfR8](https://openreview.net/forum?id=bNf0dn2qro&noteId=aZrUG46GYg) | 70 | substantive | Checks restoration precedents and the cheaper switch-count signal within a model and reconsiders after the response. |
| [AeRw](https://openreview.net/forum?id=bNf0dn2qro&noteId=gkeGCnke8P) | 60 | substantive | Allows that routing changes could help and revisits the value of the contribution after additional evidence. Limited direct tests. |

<!-- checked pages=1-36 reviews=all discussion=all -->
