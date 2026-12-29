# BitNet Distillation

Coverage | Paper: pp. 1–14 of 14 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 5 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=hsgl5Owiio#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=hsgl5Owiio) · [Chair](https://openreview.net/forum?id=hsgl5Owiio&noteId=pEYKRtRrw7) · [Reject](https://openreview.net/forum?id=hsgl5Owiio&noteId=FR3i7jgtzW)

## Does a specialist ternary model need all three stages?

The objective is to retain accuracy on one task after converting a pretrained language model to ternary weights. This is quantization-aware training. Sections 2–3 add normalization before attention and feedforward output projections, continue training on ten billion tokens, and use a task-specific FP16 teacher to match logits and within-projection token relations for queries, keys and values. Equation 12 includes supervised cross-entropy. Algorithm 1 normalizes vectors and applies a temperature, a detail to reconcile with the square-root scaling in Equation 11. Page 11 discloses author ChatGPT use for prose.

Table 1 shows the appeal. On MNLI, the Qwen3-4B teacher, direct ternary fine-tuning and BitDistill score 91.48, 76.11 and 91.40. **The comparison that tests the new training recipe is much closer.** In Table 6, on 0.6B, neither distillation term gives 86.73, logits alone 87.32, attention alone 87.67 and both 88.17. The last half point over attention alone deserves a variance estimate. Table 5 also has a two-stage result of 88.04. Almost matching the teacher does not by itself establish the necessity of each stage or the proposed weight-boundary explanation in Section 4.4.

## A comparator changes the interpretation

[cxAo](https://openreview.net/forum?id=hsgl5Owiio&noteId=klN5vBkOup) seeks scale, harder tasks and a simpler distillation baseline. The [reply](https://openreview.net/forum?id=hsgl5Owiio&noteId=bnvUWxW2ie) reports 92.66 versus FP16’s 92.71 on 8B MNLI. For 0.6B instruction following, IFEval reaches 52.6 versus 57.2. Moreover the direct ternary MNLI deficit at 8B is 11.78 points, smaller than the 4B deficit of 15.37. Extrapolating a widening gap is unsafe. The reply claims victory over SiLQ while its table assigns SiLQ 88.17 and BitDistill 87.09. Table 1 instead assigns BitDistill 88.17. The listed appendix lacks the promised SiLQ result. Leave that ranking unresolved.

[jkRC](https://openreview.net/forum?id=hsgl5Owiio&noteId=YaAKF7A2mc) asks which later layer, how the corpus was sampled, and whether smaller devices and teachers work. The [reply](https://openreview.net/forum?id=hsgl5Owiio&noteId=4SMoB9Qu4c) reports 88.13–88.21 on three random training subsets and layer 23 of 28 on **0.6B**. Section 4.4 describes that layer sweep without continued pretraining. Neither establishes the choice for the requested 4B pipeline. The [phone tests](https://openreview.net/forum?id=hsgl5Owiio&noteId=eder59ld6w) show faster decoding versus BF16, without memory profiles or a quantized teacher.

[KPvv](https://openreview.net/forum?id=hsgl5Owiio&noteId=l51S4C9vzL) supplies prior conversion work and presses on shadow weights, activation precision and training cost. The [response](https://openreview.net/forum?id=hsgl5Owiio&noteId=zie0ImomXw) narrows priority to specialization and reports 88.15, 88.17 and 83.03 MNLI with 16-, 8- and 4-bit activations. Weight histograms cannot settle whether the shadow teacher works. [Mobile results](https://openreview.net/forum?id=hsgl5Owiio&noteId=VZMyLQbLlF) also leave training step times and packing open. Five ternary symbols fit a byte because 3⁵ is 243. Five arbitrary two-bit values do not. Tables 7–8 provide hyperparameters, though Table 8’s 2,048-token maximum conflicts with page 5’s 512.

The [chair](https://openreview.net/forum?id=hsgl5Owiio&noteId=pEYKRtRrw7) credits empirical performance while finding inadequate comparisons and rationale. A sharper contribution would measure the incremental accuracy and training cost of each distillation target at equal token budgets across scales.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [cxAo](https://openreview.net/forum?id=hsgl5Owiio&noteId=klN5vBkOup) | 60 | substantive | Names the alternative that most directly tests added value. Leaves the matched training budget unspecified and gives no follow-up on the conflicting ranking. |
| [jkRC](https://openreview.net/forum?id=hsgl5Owiio&noteId=YaAKF7A2mc) | 60 | substantive | Turns later-layer selection into a concrete layer sweep and separates mobile from server conditions. Assumes a general scaling problem from a narrow size range. |
| [KPvv](https://openreview.net/forum?id=hsgl5Owiio&noteId=l51S4C9vzL) | 70 | substantive | Identifies prior conversion work and a cheaper teacher hypothesis. Conflates ternary packing with fixed two-bit fields and gives no basis for the exact memory increment. |

<!-- checked pages=1-14 reviews=all discussion=all -->
