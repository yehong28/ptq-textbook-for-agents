# The Undetected Damage of Quantization on Retrieval and How to Fix It

Coverage | Paper: pp. 1–35 of 35 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all seven author notes including three reminders, chair report and decision. The archived manuscript lacks the rebuttal’s new Tables 37–40

[Manuscript](https://openreview.net/pdf?id=AeaEhBu0iI#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=AeaEhBu0iI) · [Chair](https://openreview.net/forum?id=AeaEhBu0iI&noteId=EkiDGasjvH) · [Reject](https://openreview.net/forum?id=AeaEhBu0iI&noteId=ATke09qcnM)

## The experiment that changed the explanation

The submitted abstract attributes small retrieval margins to training with sampled negatives. It suggests a classifier learns a comfortable lead by comparing every class, while a retriever may never see its eventual runner-up in training. Yet the same text embeddings already change first choice far more often as nearest neighbors than through a frozen linear probe (Table 7, p. 18). What if the difference arises when assembling the candidate set?

[1b2h](https://openreview.net/forum?id=AeaEhBu0iI&noteId=e3O5PUtdeD) asks for an intervention. Train the classifier against sampled negatives. In the [five-dataset reply](https://openreview.net/forum?id=AeaEhBu0iI&noteId=ji6xAFFFMr), training ViT-B/16 against seven random wrong classes per step changes four-bit disagreement by at most 1.9 points at full-precision accuracies within 2.1 points. Separation drops somewhat on every dataset. The contrast does little to reproduce retrieval’s much smaller margins.

The authors then [hold the embeddings fixed](https://openreview.net/forum?id=AeaEhBu0iI&noteId=IXEXLD4Np7) and compare readouts. Picking a single example changes three to six times as many answers under quantization as picking class averages. Adding examples to Banking77’s 77 class averages expands the pool to 5,197 candidates and raises disagreement from 5.4% to 32.6%. This establishes a strong effect of the pool. Count and composition change together. Growing CLIP’s index actually *reduces* ViT-L/14 disagreement from 34.2% to 24.6% as more correct images enter the pool (Table 27, p. 27). For a sharper test, add equal numbers of near duplicates and distant distractors separately.

## Which changes matter?

[oYer](https://openreview.net/forum?id=AeaEhBu0iI&noteId=ZWnL8QoSVM) challenges the confounded training explanation, terminology and assumption that full-precision rank preservation always benefits the user. The [reply](https://openreview.net/forum?id=AeaEhBu0iI&noteId=dQ49SgRAJv) distinguishes reproducibility and judged relevance, reports losses versus gains of 5.8% versus 2.9% for Qwen3-Embedding-0.6B and corrects the near-tie argument. A distant rank can win only if its **direct score gap** is small enough. In the generation experiment, W4 GPTQ with activation ordering changes 589 of 2,255 answers, including 65 right-to-wrong and 64 wrong-to-right (Table 17, p. 22). Net accuracy conceals both flows. Table 20’s W4 buckets imply about 14,400 flips, versus 6,578 in the accompanying prose (p. 24). Reconcile the pooling before quoting that breakdown.

[dDbd](https://openreview.net/forum?id=AeaEhBu0iI&noteId=77dJL3SJa9) asks about cost, causes, binary retrieval codes and extreme bit widths. The [reply](https://openreview.net/forum?id=AeaEhBu0iI&noteId=pk4LPDdOIk) reports higher disagreement for binary codes in all 32 comparisons and near-total retrieval churn for the two tested two-bit encoders. The strict ranking lemma excludes ties, a material detail for Hamming distance. The proposed mixed-precision rule measures each layer’s effect on the original top-two difference, per parameter (p. 8). At 3.5 bits, RTN Recall@1 reaches 48.5% versus 46.0% with reconstruction scoring, itself close to random on flip recovery (Tables 12 and 36, pp. 20, 33).

## Check the guarantee separately

1b2h also questions novelty, baseline strength, the abstract’s broader quantizer range and the calibrated threshold. The [reply](https://openreview.net/forum?id=AeaEhBu0iI&noteId=ji6xAFFFMr) shows that calibrating changes in score differences accepts 11.3% of text queries versus zero under the absolute worst-case bound at level 0.10. Plain margin calibration wins narrowly on classification at 0.01. Two corrections matter. Page 4 needs the stated high quantile in **ascending** order. The conformal statement bounds the probability of accepting **and** disagreeing. Page 25 instead discusses disagreement conditional on acceptance, which can be much higher. The [chair](https://openreview.net/forum?id=AeaEhBu0iI&noteId=EkiDGasjvH) values the evaluations but rejects for presentation and overclaiming. Retain the candidate-pool intervention even if the deployment guarantee needs revision.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [dDbd](https://openreview.net/forum?id=AeaEhBu0iI&noteId=77dJL3SJa9) | 60 | substantive | Asks whether retrieval disagreement survives binary coding and more extreme rates. Little direct process evidence. |
| [oYer](https://openreview.net/forum?id=AeaEhBu0iI&noteId=ZWnL8QoSVM) | 70 | substantive | Identifies confounding in the training account and distinguishes agreement with a full-precision ranking from utility to users. |
| [1b2h](https://openreview.net/forum?id=AeaEhBu0iI&noteId=e3O5PUtdeD) | 70 | substantive | Designs a sampled-negative classifier at matched full-precision accuracy to test a causal claim about training. |

<!-- checked pages=1-35 reviews=all discussion=all -->
