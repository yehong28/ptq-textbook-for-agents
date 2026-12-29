# Beyond Reconstruction: Fisher-Regularized Post-Training Quantization for LLMs

Coverage | Paper: pp. 1–27, all extracted text including theory, supplementary tables and references. Some table cells and plot labels are out of order | Reviews: 3/3 | Discussion: 17/17 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · FZvhlChEep](https://openreview.net/pdf?id=FZvhlChEep) · [Reject](https://openreview.net/forum?id=FZvhlChEep&noteId=qxnh7p2loF)

## Why this is a particularly informative rejection

[Fig. 1, p. 2](https://openreview.net/pdf?id=FZvhlChEep#page=2) starts with a puzzle. On six tasks and three solvers, switching to task calibration can improve perplexity on task text while accuracy moves both ways. The authors ask if the reconstruction objective is missing loss sensitivity. [Eqs. 2–4, pp. 4–5](https://openreview.net/pdf?id=FZvhlChEep#page=4) add a penalty for each input column's squared weight error, scaled by the average product of squared activation and squared output-gradient norm. A labeled training loss yields Task Fisher. Last-token cross entropy on C4 yields Generic Fisher, so one checkpoint can serve many tasks. [Eq. 15, p. 17](https://openreview.net/pdf?id=FZvhlChEep#page=17) is the practical implementation. It clips and renormalizes the importance vector to mean one and multiplies by the mean activation-curvature diagonal and a chosen strength.

A plausible intervention does not by itself identify the problem. [Table 9, p. 24](https://openreview.net/pdf?id=FZvhlChEep#page=24) holds the calibration source fixed. It does not separate extra data, plain regularization and channel-specific information. [Appendix D.6, pp. 21–24](https://openreview.net/pdf?id=FZvhlChEep#page=21) finds generic-to-task cosine similarity near 0.89 yet top-decile Jaccard overlap near 0.30 on one seed. Similar scores at the model level need not imply agreement on which channels to protect.

## How the reviews changed the result

**[4aTP, 2](https://openreview.net/forum?id=FZvhlChEep&noteId=uEzJMF6DdA) read the largest gains as baseline diagnostics.** Why would GPTQ on Llama-3-70B stay near chance at four bits? Why did [Fig. 3, p. 9](https://openreview.net/pdf?id=FZvhlChEep#page=9) suggest nearly uniform error reduction for a selective penalty? The [authors disclosed](https://openreview.net/forum?id=FZvhlChEep&noteId=xQtlREPrjV) that Llama GPTQ effectively used one calibration sequence. The [corrected Llama-3-8B results, Table R7](https://openreview.net/forum?id=FZvhlChEep&noteId=522wbKjYyl) change INT4 non-multiple-choice accuracy from the original 30.30 → 39.69 to 41.33 → 41.65. The headline improvement of 9.39 points falls to 0.32 in that cell. INT3 still improves 6.78 → 10.55. The proposed replacement error profile in R9 adds Fisher on top of uniform damping. Its decile pattern is interesting, but total diagonal mass also increases.

The same reviewer requested references, selected strengths, stronger alternatives and generative tasks on other models. [Tables R5–R6](https://openreview.net/forum?id=FZvhlChEep&noteId=xQtlREPrjV) identify full precision and some missing reruns. The [QuIP defense](https://openreview.net/forum?id=FZvhlChEep&noteId=522wbKjYyl) compares INT2 and INT3 despite the question about INT4. [Table R10](https://openreview.net/forum?id=FZvhlChEep&noteId=92NS8S53jz) compares GuidedQuant with mixed results and discusses QEP without running it. [Qwen3 results](https://openreview.net/forum?id=FZvhlChEep&noteId=KD5BRdFtHo) include gains on all three INT4 solvers and a GPTQ INT3 regression. [4aTP held](https://openreview.net/forum?id=FZvhlChEep&noteId=WZYAoRxE3g) despite the corrections. The [final defense](https://openreview.net/forum?id=FZvhlChEep&noteId=EwfATsdMah) points to unaffected settings. These support a narrower claim, without restoring the original estimates.

**[1jfn, 2](https://openreview.net/forum?id=FZvhlChEep&noteId=YkOkgtaItG) split data, baseline strength and diagonal placement.** [§5.1, p. 6](https://openreview.net/pdf?id=FZvhlChEep#page=6) uses 128 segments for baseline calibration and another 1,024 for Fisher. [Tables R1–R2](https://openreview.net/forum?id=FZvhlChEep&noteId=wzow9yiQG9) reuse the same 1,024 for both in a budget control, then separately test grouped GPTQ. With groups of 128 the INT3 perplexity gain survives, 12.92 → 11.27. INT4 accuracy hardly changes and perplexity rises slightly. [The reviewer accepted the data control](https://openreview.net/forum?id=FZvhlChEep&noteId=ZYnQqJa0Nv), retaining concerns about missing reruns and accuracy.

[Tables R3–R4](https://openreview.net/forum?id=FZvhlChEep&noteId=eqyQAADWYK) compare uniform, shuffled and Fisher diagonals under a common three-strength search. Corrected INT3 perplexities are 36.85, 40.43 and 27.72. Multiple-choice means are 47.07, 45.78 and 46.49. The accuracy point estimates leave no demonstrated advantage over damping. The combined method searched nine pairs. The [closing response](https://openreview.net/forum?id=FZvhlChEep&noteId=cFZFXxCdcG) confirms that the remaining Llama GPTQ runs at 1B, 3B and 70B were pending.

**[VLMq, 2](https://openreview.net/forum?id=FZvhlChEep&noteId=CRkw96L3wv) challenged novelty, cost, mathematical consistency and dense presentation.** The [authors distinguish prior Fisher uses](https://openreview.net/forum?id=FZvhlChEep&noteId=u2BlPmgLTK) by preserving a shared input metric. [Table 7, p. 23](https://openreview.net/pdf?id=FZvhlChEep#page=23) already reports compute excluding loading. On 8B, Fisher adds 279 seconds versus 423 for one GPTQ run. [The normalization reply](https://openreview.net/forum?id=FZvhlChEep&noteId=uaRMayQkwS) clarifies a fixed AWQ block coefficient versus a changing detached ratio in SliderQuant, consistent with [Appendix B.3, p. 18](https://openreview.net/pdf?id=FZvhlChEep#page=18). [VLMq remained unconvinced](https://openreview.net/forum?id=FZvhlChEep&noteId=s7bvDhvSm4). The [authors narrow the SliderQuant interpretation](https://openreview.net/forum?id=FZvhlChEep&noteId=1OTENnz2Rf). Exact insertion of a metric should also be distinguished from finding its exact discrete optimum.

## A stronger test for future work

The [chair](https://openreview.net/forum?id=FZvhlChEep&noteId=ZL8KR43mNZ) identifies revalidation, missing comparisons and damping as distinct issues. Keep the textbook's permutation test. Add a nuance. Mass is matched **at each common strength**. Separately tuning each method can select different strengths, so publish both paired curves and tuned endpoints. Even when there is no explicit Hessian, a uniform weight-error penalty and a shuffled penalty are available controls for AWQ or SliderQuant. A positive effect versus no penalty there still leaves the value of channel identity open.

Additional thread records · [Authors 12](https://openreview.net/forum?id=FZvhlChEep&noteId=6yzLs8lSza) · [Authors 13](https://openreview.net/forum?id=FZvhlChEep&noteId=Y1utQT327z) · [Authors 14](https://openreview.net/forum?id=FZvhlChEep&noteId=qgXsisJfqO)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [VLMq](https://openreview.net/forum?id=FZvhlChEep&noteId=CRkw96L3wv) | 50 | mixed | Raises relevant mathematical and cost issues, with little indication of which evidence would change the remaining verdict. |
| [4aTP](https://openreview.net/forum?id=FZvhlChEep&noteId=uEzJMF6DdA) | 70 | substantive | Treats an unusually bad baseline as a diagnostic and identifies the exact model and precision at issue. |
| [1jfn](https://openreview.net/forum?id=FZvhlChEep&noteId=YkOkgtaItG) | 70 | substantive | Separates extra Fisher data from weighting and placement. The follow-up keeps downstream accuracy distinct from the proxy. |

<!-- checked pages=1-27 reviews=all discussion=all -->
