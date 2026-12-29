# Mixed precision inference for Diffusion language models
Coverage | Paper: submitted extracted text pp. 1–20 of 20 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=LhoYVUdwzO) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=LhoYVUdwzO&noteId=PgFk9YdksM)

## Which error reaches the next denoising step?

A masked diffusion model may change a distribution without changing any decision. Conversely a tiny change can alter the chosen token or which position the sampler commits first. [Sections 3.1–3.2](https://openreview.net/pdf?id=LhoYVUdwzO#page=4) distinguish KL on identical inputs, agreement with floating-point commitments, and divergence in the eventual text. Under bounded logit perturbations with common conditional variance and decorrelated centered components, [Appendix B, pp. 15–17](https://openreview.net/pdf?id=LhoYVUdwzO#page=15) bounds expected KL by constants times 1 − max p. The intermediate quantity is the weighted variance of logit error. Under the stated covariance model its expectation is σ² times 1 − ∑p². This proves a relation to **floating-point** uncertainty under the noise assumptions. The runtime substitution of quantized confidence and the prediction of irreversible flips require separate validation.

[Figures 3–5](https://openreview.net/pdf?id=LhoYVUdwzO#page=5) show spikes at block ends when hard tokens remain. Quantizing one 16-step block leaves 40% of outputs identical to the reference. Increasing recent entropy among committed tokens appears to mark vulnerable examples. The global correlation in Figure 5 is with KL, a different endpoint. [Appendix C](https://openreview.net/pdf?id=LhoYVUdwzO#page=17) reports a missing trend in the penultimate-block intervention. A calibrated threshold pair uses both uncertainty and the slope of recent entropy. After eight floating-point startup passes, rejection delays only the flagged tokens, invokes a floating-point next step and adds passes to finish the block [Section 4](https://openreview.net/pdf?id=LhoYVUdwzO#page=7). This changes both arithmetic precision and the denoising algorithm.

## What the three reviews separate

- [AAak](https://openreview.net/forum?id=LhoYVUdwzO&noteId=u4Xqmk32n1) credits GSM8K recovery from 69.8 to 74.7 against 74.8 FP16 and the breadth of static schedules. They ask for a modern backbone such as SDAR, actual switch and dual-residency costs, matched floating-point and total step budgets, and an unambiguous definition of the history window. The equations use step indices while the entropy statistic refers to committed tokens. With a varying number of commitments per step, aggregation and the unit of history matter.
- [16t2](https://openreview.net/forum?id=LhoYVUdwzO&noteId=FIMxzjchfi) values the two signals and requests measurements of latency, throughput, first-token delay, memory and prompt and batch dependence, including Fast-dLLM. [Table 2](https://openreview.net/pdf?id=LhoYVUdwzO#page=9) shows why. On GSM8K Fast-dLLM alone scores 79.5 with 30% fewer passes. The combination scores 78.8 with 12% fewer passes, 69.8% of them quantized. The removed steps are often the easiest ones to quantize. The schedules compete for the same savings. [Table 3](https://openreview.net/pdf?id=LhoYVUdwzO#page=15) offers a Dream GSM8K test with W4A8, far short of the requested matched six-task W4A4 replication.
- [QAE8](https://openreview.net/forum?id=LhoYVUdwzO&noteId=SSpGhDmWQT) values the local versus propagated distinction and challenges the perturbation assumptions, rejection confound and independent contribution of the entropy slope. Table 4 gives 69.5 for slope alone, 69.8 for pure quantization, 73.0 for uncertainty alone and 74.8 combined. These figures omit matched counts. [Figure 13](https://openreview.net/pdf?id=LhoYVUdwzO#page=18) varies the window and measures correlation with KL. It leaves open whether slope predicts harmful downstream changes conditional on confidence and block position.

## Correcting the speed and attribution claims

[Appendix C.1](https://openreview.net/pdf?id=LhoYVUdwzO#page=19) profiles a BF16 step at 15.79 ms, assumes 2.5× faster quantizable operations over 85.4% of time and infers 2.05× per W4A4 pass. At 80% W4A4 and unchanged pass count that implies roughly 1.69×, near the stated 1.66×. Using Table 2's mixed-only 77.6% and 5.3% additional passes instead implies about 1.57× before switch overhead. These are illustrative calculations under different pass mixes. The [chair](https://openreview.net/forum?id=LhoYVUdwzO&noteId=0gCwVI05HC) reports later real-kernel latency consistent with the estimate. **The archive has no corresponding author reply**, so the hardware details cannot be checked here. Memory and attribution remained open.

Teach a factorial experiment. Fix masks, initial prompts and the counts of both precision calls. Cross adaptive versus fixed precision placement with adaptive versus shuffled deferrals, matching block positions. Measure conditional flip probability, eventual answer change and latency including extra passes. If slope helps only when deferrals move, the useful innovation may be a better commitment policy even on a single-precision model.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [AAak](https://openreview.net/forum?id=LhoYVUdwzO&noteId=u4Xqmk32n1) | 60 | substantive | Relates the small remaining quality gap to actual switch costs and a newer backbone. No direct deployment check. |
| [16t2](https://openreview.net/forum?id=LhoYVUdwzO&noteId=FIMxzjchfi) | 60 | substantive | Specifies service metrics and workload dependence with a concrete Fast-dLLM alternative. Limited evidence of process beyond the request. |
| [QAE8](https://openreview.net/forum?id=LhoYVUdwzO&noteId=SSpGhDmWQT) | 70 | substantive | Distinguishes propagated error from local perturbation and identifies rejection as a confound when testing the entropy slope. |

<!-- checked pages=1-20 reviews=all discussion=all -->
