# MoTE · What does an equal-memory comparison actually establish?

[ICLR 2026 manuscript](https://openreview.net/pdf?id=lnF1grFlBK#page=1) · [Chair](https://openreview.net/forum?id=lnF1grFlBK&noteId=M8aXhvZUkZ) · [Rejected](https://openreview.net/forum?id=lnF1grFlBK&noteId=Gh3HwYRGAL) · [Scale as a competing explanation](../../contrarian.md)

## The intended intervention

The authors start with a competent multimodal dense model. They want more capacity without keeping many copies of the dense feed-forward network in high precision. [Sections 3–4](https://openreview.net/pdf?id=lnF1grFlBK#page=3) retain one frozen shared path and train four ternary routed experts with INT8 activations. Each token uses the shared path and one routed path. The comparison system activates two of four ordinary experts. Their active counts agree. The number of stored weights, which weights receive training and which paths can be selected differ. The implementation stores a three-symbol weight in two bits. The training optimizer retains high-precision state.

[Table 1](https://openreview.net/pdf?id=lnF1grFlBK#page=5) reports 6.8 versus 18.1 GB for expert storage at the 3B base size. These are neither complete device allocations nor time estimates. [Table 2](https://openreview.net/pdf?id=lnF1grFlBK#page=6) gives the nine-task difference before additional PTQ as −0.6, +1.7 and +1.6 points at 0.5B, 1.5B and 3B. The change between the first two is interesting. It does not identify scale as the cause.

## Reconstruct the comparison the reviewer requested

[WdCd](https://openreview.net/forum?id=lnF1grFlBK&noteId=KPf5tq3biS) liked the straightforward shared path and asked whether the method itself made quantization easier. They wanted the same model measured before and after PTQ. The [authors](https://openreview.net/forum?id=lnF1grFlBK&noteId=RnGDFQAPqn) defended accuracy at the same memory cap and [pointed to the allocation](https://openreview.net/forum?id=lnF1grFlBK&noteId=CRxCd0wJRa). The [reviewer](https://openreview.net/forum?id=lnF1grFlBK&noteId=wLf6pwGQZN) kept their assessment, emphasizing omitted tasks, a cross-model comparison in §4.4, and the absence of an expert-count sweep. The [later reply](https://openreview.net/forum?id=lnF1grFlBK&noteId=FzqXtd2ZBl) makes the narrower goal of showing feasibility clear and acknowledges the stronger backbone in §4.4.

We can answer part of the question from [Tables 2–3](https://openreview.net/pdf?id=lnF1grFlBK#page=6) without a new run. Restrict the uncompressed rows to the five tasks that actually have a PTQ result, keeping the same order in both tables. These are means calculated from the rounded 3B cells.

| System and condition | MMMU | MMB | Seed 2+ | AI2D | DocVQA | Mean |
|---|---:|---:|---:|---:|---:|---:|
| MoE-LLaVA before PTQ | 42.3 | 75.4 | 56.2 | 73.5 | 60.1 | 61.50 |
| MoE-LLaVA at 3.4 GB | 37.7 | 69.7 | 52.2 | 67.5 | 56.8 | 56.78 |
| MoTE before extra PTQ | 43.4 | 74.5 | 57.5 | 73.9 | 61.3 | 62.12 |
| MoTE at 3.4 GB | 42.8 | 71.9 | 56.9 | 73.0 | 60.9 | 61.10 |

The 4.32-point gap equals a 0.62-point initial advantage plus a 3.70-point difference in losses. The latter compares a 4.72-point loss when applying three-bit GPTQ to the baseline with a 1.02-point loss when only MoTE’s shared path needs four-bit PTQ. [Section 4.3](https://openreview.net/pdf?id=lnF1grFlBK#page=7) explicitly describes this asymmetry. It is useful for choosing a whole system at the stated expert budget. It leaves sensitivity to a common intervention, missing tasks, and uncertainty over seeds unanswered.

The [last defense](https://openreview.net/forum?id=lnF1grFlBK&noteId=OoBfv4j84w) describes identical routing and optimizer settings. [Appendix A](https://openreview.net/pdf?id=lnF1grFlBK#page=14) specifies one shared plus one selected versus two selected, a 3B stage-III learning rate of 0.0001 versus 0.00002 and a different weight-decay schedule. Matched active count is a weaker condition. [Table 6](https://openreview.net/pdf?id=lnF1grFlBK#page=8) also changes trainability with shared-expert precision. The comparison is evidence for preserving the pretrained branch as a package. It cannot isolate freezing, precision or protection against forgetting.

## Other reviewers and the eventual decision

* [Pw5W](https://openreview.net/forum?id=lnF1grFlBK&noteId=mOSGCUWzOm) valued the integration and training guidance. They conflated three levels with three bits, yet their proposed comparison still matters. Halve the routed expert count and double the stored bits per weight. Also compare a dense four-bit model that a practitioner might actually deploy. The [reply](https://openreview.net/forum?id=lnF1grFlBK&noteId=OpZcBwNv9h) explains why a different dense model cannot isolate the upcycling mechanism. That leaves the deployment choice open. Binary versus ternary in Table 5 answers a separate question.
* [xX1m](https://openreview.net/forum?id=lnF1grFlBK&noteId=E7P3MB4Ppa) credited the ablations and questioned seed variation, LoRA, training cost, weight access and a quantized starting checkpoint. The [authors](https://openreview.net/forum?id=lnF1grFlBK&noteId=qEkv6LsFms) confirm single runs and reasonably distinguish adapter training savings from compressed expert storage. Starting with an eight-bit model remains a proposal. The [request for latency](https://openreview.net/forum?id=lnF1grFlBK&noteId=nmiz8iuWWh) elicited [a bandwidth argument](https://openreview.net/forum?id=lnF1grFlBK&noteId=EkObwaYVDh), with no timing table. Appendix A’s 43.3 and 41.8 hours are for training. The [two](https://openreview.net/forum?id=lnF1grFlBK&noteId=DzIs5EuSav) [reminders](https://openreview.net/forum?id=lnF1grFlBK&noteId=Oa89cr0WK2) add no measurements.
* The chair wanted baselines and interventions that could distinguish the explanations. Their score projections are estimates. Only WdCd explicitly confirmed keeping the score in these exchanges.

[Appendix B](https://openreview.net/pdf?id=lnF1grFlBK#page=15) reports initialization gains of 1.0, 1.5 and 0.3 points. Appendix C includes routing plots whose curves are absent from the text extraction. The paper describes modality preferences. No independent visual estimate or causal specialization claim is made here.

## Transfer

Split a broad claim into three tables before collecting data. Compare complete recipes at a fixed cost for a buying decision. Compare each recipe against itself on the common evaluation set to measure its loss. Vary one component within the architecture to explain that loss. One table can answer the first question well while leaving the third entirely open.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [xX1m](https://openreview.net/forum?id=lnF1grFlBK&noteId=E7P3MB4Ppa) | 60 | substantive | Identifies which dense weights must be accessible and asks about starting from a quantized checkpoint. |
| [Pw5W](https://openreview.net/forum?id=lnF1grFlBK&noteId=mOSGCUWzOm) | 50 | mixed | Conflates levels and bits but proposes a useful trade between expert count and width. Neither settles authorship. |
| [WdCd](https://openreview.net/forum?id=lnF1grFlBK&noteId=KPf5tq3biS) | 60 | substantive | Asks whether the architecture itself is more tolerant and proposes a within-model before-and-after comparison. |

<!-- checked pages=1-22 reviews=all discussion=all -->
