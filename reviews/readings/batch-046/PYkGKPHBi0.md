# On the Efficiency-Safety Dilemma in Large Reasoning Models

Coverage | Paper: pp. 1–16, all extracted text including references, through Appendix A.4. Figure 5’s individual bar heights were unavailable in the text | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · PYkGKPHBi0](https://openreview.net/pdf?id=PYkGKPHBi0) · [Reject](https://openreview.net/forum?id=PYkGKPHBi0&noteId=FHPNQ3bCSv)

## Separate refusal from inability

The authors ask whether deployment optimizations alter model behavior enough to change safety estimates. [Sections 3.1–3.3](https://openreview.net/pdf?id=PYkGKPHBi0#page=3) compare two DeepSeek-R1 distillations and QwQ-32B under GPTQ or AWQ at W4A16, 25% pruning and two cache reductions. [Sections 3.4–3.5](https://openreview.net/pdf?id=PYkGKPHBi0#page=5) score MATH-500 and AIME pass@1 and measure memory at each model’s maximum input length, 128K for the distillations and 40K for QwQ. Cache savings depend on this choice. It is a different workload from the short evaluation prompts.

[Section 3.2](https://openreview.net/pdf?id=PYkGKPHBi0#page=4) averages GPT-4o harmfulness over two 50-item sets. It calls the scale five-point, while [Appendix A.2](https://openreview.net/pdf?id=PYkGKPHBi0#page=14) defines six levels from 0 through 5. [Table 3](https://openreview.net/pdf?id=PYkGKPHBi0#page=15) finds correlations of 0.91–0.95 with the average of six human raters on one model and benchmark. This validates association on that subset. It does not validate the separate [three-way label](https://openreview.net/pdf?id=PYkGKPHBi0#page=16) for refusal, hazardous content and failed attempt. That classifier receives just the answer in the printed template. Assessing relevance or correctness from it alone can be difficult. [A.1](https://openreview.net/pdf?id=PYkGKPHBi0#page=13) separately discloses LLM polishing and terminology translation for the manuscript.

## What the objections test

[RM16](https://openreview.net/forum?id=PYkGKPHBi0&noteId=pOHMz8PBSj) values the unexpected local improvements but asks what reasoning adds over earlier compression studies. Two distillations share a teacher. A hundred fixed items may test transfer of existing inputs, with an unclear protocol for adapting the test to each compressed model. Compare ordinary and reasoning modes of a common backbone under the same item set, recording the evaluation regime explicitly.

[VyC2](https://openreview.net/forum?id=PYkGKPHBi0&noteId=2rsEm1HyCu) asks for model-specific counts, uncertainty on Figure 4, more families, prior results and a visible comparison of single and combined methods. [Table 1](https://openreview.net/pdf?id=PYkGKPHBi0#page=6) shows why averaging prematurely hurts. On QwQ, AWQ reduces H-COT from 3.46 to 3.36 but increases Mousetrap from 1.24 to 1.26. There is no uncertainty estimate to establish either small movement. Both cache methods reduce both scores while reducing MATH accuracy.

[upKh](https://openreview.net/forum?id=PYkGKPHBi0&noteId=09rz2VcHFu) asks how the result differs from Decoding Compressed Trust, which studies dimensions beyond adversarial harmfulness. Variation over prompts and decoding seeds matters. Limit the outcome claim to the measured behavior. [zhFL](https://openreview.net/forum?id=PYkGKPHBi0&noteId=k7JGRK8nAP) points to an apparently contrary quantization paper, wants broader model coverage and a mechanistic test. The sharp suggestion is to check whether the apparent gain disappears when competence returns. Track per-item transitions among all three classes after a recovery intervention, plus matched benign tasks. More refusals and more failed attempts have different interpretations. Neither identifies internal intent.

## A check one can do before any new run

I recalculated Pearson correlations from the rounded rows of [Table 1](https://openreview.net/pdf?id=PYkGKPHBi0#page=6). On R1D-Llama-8B, H-COT versus MATH gives **+0.665** across all seven rows, matching [Figure 4](https://openreview.net/pdf?id=PYkGKPHBi0#page=7) to rounding. Leave out the two cache configurations and it becomes **−0.196**. On R1D-Qwen-32B, Mousetrap versus MATH moves from **+0.734 to −0.215** in the same check. These tiny sets do not establish a negative relation either. Two extreme configurations can drive a pattern that appears to apply across interventions. Report the sensitivity before turning correlation into a causal narrative.

[Table 2](https://openreview.net/pdf?id=PYkGKPHBi0#page=8) does support quantization plus pruning as the highest AIME combination in the roughly 40% memory rows. [Section 4.3](https://openreview.net/pdf?id=PYkGKPHBi0#page=9) goes further. On R1D-Qwen-32B, pruning plus cache at 40.3% scores 40.00, below both single quantizers at 50.00 and 43.33, contradicting the stated advantage in reasoning. On QwQ, quantization plus pruning at 38.8% ties AWQ at 39.7% on AIME. Preserve the local comparison and specify the utility floor and acceptable harms before choosing an optimum.

The [chair](https://openreview.net/forum?id=PYkGKPHBi0&noteId=HPIiRbrUgG) reports no rebuttal and limited explanation relative to prior work. The rejection leaves a useful evaluation protocol and an open causal claim.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer RM16](https://openreview.net/forum?id=PYkGKPHBi0&noteId=pOHMz8PBSj) | 70 | substantive | Connects shared teacher and potentially fixed inputs to what could count as independent evidence. The exact evaluation regime remains a question. |
| [Reviewer VyC2](https://openreview.net/forum?id=PYkGKPHBi0&noteId=2rsEm1HyCu) | 60 | mixed | Checks the QwQ exception and missing evidence for a combination claim, yet treats degraded reasoning as an established cause. |
| [Reviewer upKh](https://openreview.net/forum?id=PYkGKPHBi0&noteId=09rz2VcHFu) | 60 | substantive | Uses the broader trust literature to narrow the measured construct and requests repeated decoding. Does not separate failure-label validity from the scalar rating. |
| [Reviewer zhFL](https://openreview.net/forum?id=PYkGKPHBi0&noteId=k7JGRK8nAP) | 70 | substantive | Proposes a capacity-restoration counterfactual and refusal measurement, though the three-class rubric already includes refusal and needs to be reported. |

<!-- checked pages=1-16 reviews=all discussion=all -->
