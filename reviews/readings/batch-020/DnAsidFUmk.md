# Quantize Once, Adapt in Place — Zeroth-Order Optimization with Detectable Signals

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=DnAsidFUmk#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=DnAsidFUmk) · [Chair](https://openreview.net/forum?id=DnAsidFUmk&noteId=v68lsofDHj) · [Accept](https://openreview.net/forum?id=DnAsidFUmk&noteId=87aipoNt3D)

## The baseline that keeps the parameters identical

QPZO freezes packed weights and quantization metadata and updates only existing floating-point embeddings, normalization and head tensors. Two forward passes on the same minibatch estimate one directional derivative (pp. 3–4). This can still mean 1.09 billion trainable parameters on Qwen2.5-7B (Table 5, p. 22). Table 1, p. 7 beats frozen performance throughout, yet trails fully dequantized MeZO on all six SQuAD comparisons. Page 10 discloses AI help including ideation and developing and checking proofs. Code was outside this reading.

[ofac](https://openreview.net/forum?id=DnAsidFUmk&noteId=LyWRlTFigq) keeps the parameter set identical and changes the optimizer. On Qwen GPTQ SST-2 [AdamW](https://openreview.net/forum?id=DnAsidFUmk&noteId=IqOCp4Du1v) scores 96.33 against 94.95 for QPZO, taking 23.55 versus 9.32 GiB and 36.40 versus 18.81 minutes. That identifies a price for the extra accuracy on these runs. The same reply broadens quantizer coverage to VPTQ and lower bits. An INT2 rise from 0.11% to 39.56% on binary classification deserves a check on invalid answers before celebrating recovery. The [positive review update](https://openreview.net/forum?id=DnAsidFUmk&noteId=0WpLmiKhks) asks about task complexity. [SAMSum](https://openreview.net/forum?id=DnAsidFUmk&noteId=Q3gpQnf8He) improves ROUGE-L from 26.83 to 33.01 against frozen, leaving the optimizer comparison on one task.

[wLzj](https://openreview.net/forum?id=DnAsidFUmk&noteId=LUC5wDvRIm) regards the mathematical steps as familiar and wants practical alternatives. [DoRA with AdamW](https://openreview.net/forum?id=DnAsidFUmk&noteId=sdaRQQqmXp) matches 94.95 using 10.50 GiB in 60.07 minutes, a much smaller memory gap than same-space AdamW. These baselines answer different questions. [After prompting](https://openreview.net/forum?id=DnAsidFUmk&noteId=KzNLNkftoH), [wLzj raises](https://openreview.net/forum?id=DnAsidFUmk&noteId=cqAMjU8VNo) while retaining the generality concern. [Promised extensions](https://openreview.net/forum?id=DnAsidFUmk&noteId=OsQLttdtkU) add no completed comparisons here.

[NNVn](https://openreview.net/forum?id=DnAsidFUmk&noteId=kzYh84BZEF) asks when adaptation follows quantization and whether the learning rate rounds away. [Local data arriving after deployment](https://openreview.net/forum?id=DnAsidFUmk&noteId=BR6J71kJM2) motivates the constraint and the rate remains floating point. [Concerns resolved at unchanged 2](https://openreview.net/forum?id=DnAsidFUmk&noteId=LTI7K7x5Bn), explicitly citing scale coarseness. The [acknowledgment](https://openreview.net/forum?id=DnAsidFUmk&noteId=mtmrVc3zgu) and [summary](https://openreview.net/forum?id=DnAsidFUmk&noteId=OTGvzdusXj) concur.

The [chair](https://openreview.net/forum?id=DnAsidFUmk&noteId=v68lsofDHj) retains a sharper theoretical concern despite [acceptance](https://openreview.net/forum?id=DnAsidFUmk&noteId=87aipoNt3D). Theorem 1, pp. 5, 15, guarantees positive **expected** alignment under bounded mean-square measurement error. Local expected descent additionally constrains curvature and step size. Table 2, p. 8 demonstrates the distinction. QPS plus LoRA passes the signal test five times with zero validated decreases. Random spaces achieve 16 post-hoc decreases without certification. Even the 1,024 directions and four references per direction on p. 20 are an offline diagnostic. Evaluate variance, accepted steps and final task quality separately.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [NNVn](https://openreview.net/forum?id=DnAsidFUmk&noteId=kzYh84BZEF) | 60 | mixed | Elicits a plausible deployment chronology and clarifies score interpretation. The learning-rate concern confuses frozen storage and update precision. |
| [ofac](https://openreview.net/forum?id=DnAsidFUmk&noteId=LyWRlTFigq) | 70 | substantive | Holds the parameter set fixed and asks for all three resource and performance measures. Follow-up flags task scope without probing the anomalous INT2 baseline. |
| [wLzj](https://openreview.net/forum?id=DnAsidFUmk&noteId=LUC5wDvRIm) | 60 | substantive | Identifies familiar ingredients and changes recommendation on the hardware comparison. Broader evidence remains pending. |

<!-- checked pages=1-23 reviews=all discussion=all -->
