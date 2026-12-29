# When Quantization Helps — Corrective Computation in Low-Bit Language Models

Coverage | Paper: pp. 1–17, all extracted text including references and appendices. The 23-page revision described in discussion is outside this reading | Reviews: 3/3 | Discussion: 10/10 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · GYm4mg9yGQ](https://openreview.net/pdf?id=GYm4mg9yGQ) · [Accept](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=DVc41AmWjf)

## Four questions, four denominators

Quantization can correct an answer while reducing overall accuracy. The authors ask what supports an individual correction and whether useful changes can be learned across inputs. Each stage changes the object of study.

1. **Occurrence.** [Section 5.1, p. 4](https://openreview.net/pdf?id=GYm4mg9yGQ#page=4) counts 602 Llama wrong-to-correct and 1,004 correct-to-wrong transitions on 14,042 MMLU items. That nets −402 correct answers. Sixty-two FineWeb documents improved under both GPTQ and AWQ against 1.495 expected under independence. Shared susceptibility of examples can produce enrichment even if the two perturbations need no special common corrective process.
2. **Participation.** [Sections 3–6, pp. 3–6](https://openreview.net/pdf?id=GYm4mg9yGQ#page=3) multiply the displacement between complete quantized and reference runs by a target-loss gradient at the reference. Restoring 128 favorable channels reverses 58.18% of **selected** Llama corrections versus 3.64% with random same-sign channels. [Figure 2, p. 6](https://openreview.net/pdf?id=GYm4mg9yGQ#page=6) shows different channels with matched aggregate contribution recover much of the effect. Count is allowed to change. That supports functional participation and weakens a claim about unique channel identity.
3. **Sharing.** [Equations 13–22, pp. 7–8](https://openreview.net/pdf?id=GYm4mg9yGQ#page=7) fix the quantized input to a single gate and use gradients at its quantized output. Keep favorable changes, reverse adverse ones, then fit a basis on other inputs. The held-out projection still uses the answer to construct the adjustment. Rank eight retains 96.06% of the total oracle cross-entropy reduction on HANS and 24.77% on MMLU. Shared and residual effects are measured separately at a common scale. Adding them as fractions of an accuracy gain would be wrong twice.
4. **Learning.** [Section 8, p. 9](https://openreview.net/pdf?id=GYm4mg9yGQ#page=9) trains a modifier without the basis. Its additional supervision rewards fitted gradient-parallel correction and penalizes orthogonal quadratic cost. These directional fits omit interactions covered separately in [Appendix A, p. 14](https://openreview.net/pdf?id=GYm4mg9yGQ#page=14). Neither gradient nor answer is needed at inference. [Table 6, p. 17](https://openreview.net/pdf?id=GYm4mg9yGQ#page=17) shows a 7.41-point HANS lead over unadapted full precision, of which only 1.28 points distinguish the two matched Q4 objectives.

## How controls changed the story

**[8Gjj](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=GYx6fyASYQ)** liked the matched objectives but requested generic noise and matched adaptation on full precision. In the [reply](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=0XZoxvbAjx), shuffling the same error values within true GPTQ row groups increased mean FineWeb NLL degradation from 0.0726 to 0.2091. Placement matters. Yet restoration also reversed 50.91% of Gaussian and 49.48% of row-permuted corrections versus 58.18% under GPTQ. Each method selected its own corrected items. That demonstrates recurrence without estimating a matched difference in propensity. Full precision C/D achieved 69.41% on HANS against 66.26% for BASE, a larger increment than on Q4 in that comparison.

**[gti7](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=sheZWnTemf)** questioned the same missing null, asked about seeds and proposed an alternative explanation for rank concentration. Binary labels might constrain the gradient. [The reply](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=kBsfdvYbIo) and [algorithm](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=VeeS0ZOKdh) keep the four-choice prompt, activations and evaluation fixed while restricting source gradients to the gold answer and one distractor. Retention barely changes, from 24.77% to 24.74%. That rules against source gradient option count alone. Qwen also differs between two four-choice tasks. On HANS the additional training gain ranges from −1.39 to +7.24 points across five initializations. BoolQ retains 69.09% diagnostically yet averages just +0.012 points. The [reviewer raised the score](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=Fyueg0glw9) without attributing it to any one experiment.

**[WiHX](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=gnwQ6bzyNh)** wanted fewer overlapping diagnostics and broader evidence. The [reply](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=plYfbZ3czY) distinguishes reference points and extends restoration to W3 GPTQ, W4 OmniQuant, BoolQ and ARC-Challenge. The result on W3 FineWeb covers just seven improved documents. The [reviewer reported concerns addressed](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=NuTwQA823A) and stated an increase to 3. The archived review already displays 3.

## What to keep

The authors' [revision map](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=POjOZBqxid) and [summary](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=lRi1V2RLVF) distinguish perturbation effects from specificity. The [chair](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=cBq4DgrtdD) accepted the narrower empirical contribution and described consensus. Two explicit score updates are visible. Keep that distinction in the textbook. For a new project, try the same intervention after generic perturbations at matched aggregate damage, then compare changes on common questions stratified by original margin. Treat a diagnostic as a predictor of adaptation only after predicting the incremental gain across fresh tasks and seeds.

Additional thread records · [Authors 10](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=dtR3ZcB7hJ) · [Authors 13](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=sayHKswwFY)

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [WiHX](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=gnwQ6bzyNh) | 60 | mixed | Connects overlapping diagnostics to scope. The brief score change does not identify which new result mattered most. |
| [gti7](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=sheZWnTemf) | 70 | substantive | Offers label structure as an alternative source of the low rank and asks for a null comparison. |
| [8Gjj](https://openreview.net/forum?id=GYm4mg9yGQ&noteId=GYx6fyASYQ) | 70 | substantive | Requests both generic perturbations and a full-precision adaptation control, separating the source of a gain from the update. |

<!-- checked pages=1-17 reviews=all discussion=all -->
