# Language Model-Driven Data Pruning Enables Efficient Active Learning

Coverage | Paper: pp. 1–22 of 22 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 15 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=jBatISjqSn#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=jBatISjqSn) · [Chair](https://openreview.net/forum?id=jBatISjqSn&noteId=ByhUMK2vVY) · [Reject](https://openreview.net/forum?id=jBatISjqSn&noteId=jLbNHgkE9i)

## Can the proposed reweighting ever change the ranking?

ActivePrune reduces the work of active learning by sending only a quarter of the unlabeled pool to an acquisition function, which selects one percent of the original data for simulated annotation in each of five rounds. KenLM scores everything cheaply. Examples with low perplexity enter directly and a four-bit Gemma-2B judges a subset of high-perplexity candidates (§§3–4). The interesting claim in Proposition 1 is that moving scores after each round brings underrepresented examples forward.

There is a problem with the published rule. Fix the recently labeled scores and let A(p) be the average absolute distance of a candidate score p from them. For p above q, the triangle inequality gives A(p) − A(q) ≤ p − q. Equation 2 and Appendix A therefore imply

    new(p) − new(q) ≥ (1 − β)(p − q).

At the reported β = 0.1 (p. 8), every strict ordering among remaining candidates survives. The gap may shrink without ever crossing zero. Removing labeled examples changes who reaches the cutoff even without reweighting. If both candidate groups are defined by rank, repeating the update cannot change their membership for the same remaining pool. Nor does admission to the pool guarantee acquisition. Appendix A assumes a lasting separation in adjustment factors and introduces probabilistic sampling where the implementation describes ranking.

That makes Table 3's 30.85 versus 30.34 ROUGE-L with and without reweighting a reproducibility question. Run both paths from identical labels and random states, log the first differing candidate and check whether code uses different score versions, stochastic sampling or a magnitude threshold. Algorithm 1 (p. 18) also omits the restriction to m candidates when calling the LLM. Clarify that restriction and the allocation between stages.

## The reviews elicited new data without settling the mechanism

[WT6c](https://openreview.net/forum?id=jBatISjqSn&noteId=q9Vk4CIUyJ) requested evidence for underrepresented examples, distribution shift, stronger metrics, prior work, BERT and contrastive acquisition. The [new diversity test](https://openreview.net/forum?id=jBatISjqSn&noteId=wtFJhhpe8e) measures spread in perplexity itself (Table 8), with equal first-round values and gains thereafter. Independent subgroup counts and evaluation on an unseen domain would better address the question. The [additional metrics](https://openreview.net/forum?id=jBatISjqSn&noteId=U454wVDw9y) include COMET on medical translation and SummaC on summaries. Table 7 favors ActivePrune after the first round. [WT6c updated](https://openreview.net/forum?id=jBatISjqSn&noteId=wbywBxG6An).

[doHz](https://openreview.net/forum?id=jBatISjqSn&noteId=BkaAwqsDAc) asked for a lightweight competitor, transfer across domains and adaptation to the downstream model. The [k-means comparison](https://openreview.net/forum?id=jBatISjqSn&noteId=yhkQAYcA2F) ends at 92.38 F1 versus 93.25, though UPS reaches 93.21 (Table 11). Downstream choices influence which examples leave the pool. The extra effect of reweighting remains in doubt. A [second response](https://openreview.net/forum?id=jBatISjqSn&noteId=vyzCnxZiKh) separates prompt scoring from perplexity and adds BERT. [doHz raised the score](https://openreview.net/forum?id=jBatISjqSn&noteId=jJXA3Dh8hZ) while requesting [more domain evidence](https://openreview.net/forum?id=jBatISjqSn&noteId=xKMlxiEAou).

[WdAB](https://openreview.net/forum?id=jBatISjqSn&noteId=yIaI2uxFrO) distinguished quality from diversity and questioned the speed comparison. The [two paths](https://openreview.net/forum?id=jBatISjqSn&noteId=itfF9OIoUT) allow unusual examples to enter if deemed useful. [Scoring fewer items](https://openreview.net/forum?id=jBatISjqSn&noteId=a9uld3g2Qh) plausibly saves time. Table 2 gives 840 versus 36,010 seconds pruning against ASK-LLM, roughly 43-fold. End-to-end it is 42,240 versus 77,410, about 1.83-fold. Neither supports the reply's 100-fold claim. The 74.5% saving compares against no pruning. [WdAB raised the score with reservations](https://openreview.net/forum?id=jBatISjqSn&noteId=gs4GkX0Jem).

[5xZ3](https://openreview.net/forum?id=jBatISjqSn&noteId=7RutApENSh) misread the speed comparison against random pruning, which takes just 12 seconds, yet caught notation issues and pressed on small gains and judge reliability. The [answer](https://openreview.net/forum?id=jBatISjqSn&noteId=tAupEgMSYe) cites a summarization hallucination rate that cannot bound binary ranking errors, alongside [index corrections](https://openreview.net/forum?id=jBatISjqSn&noteId=KDgRu2bb1U). [Reservations persisted](https://openreview.net/forum?id=jBatISjqSn&noteId=gSeIE9DqBD). The [chair](https://openreview.net/forum?id=jBatISjqSn&noteId=ByhUMK2vVY) cites evaluation and baseline concerns despite [many additions](https://openreview.net/forum?id=jBatISjqSn&noteId=YL8qMsK733). The rank argument above is an independent check.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [5xZ3](https://openreview.net/forum?id=jBatISjqSn&noteId=7RutApENSh) | 60 | mixed | Catches the set update and ranking terminology and revisits scorer reliability. Uses the wrong timing comparator and calls KenLM another LLM. |
| [WdAB](https://openreview.net/forum?id=jBatISjqSn&noteId=yIaI2uxFrO) | 70 | substantive | Separates quality from score spread and distinguishes the baselines on follow-up. Accepts the proof without checking the ordering invariant. |
| [WT6c](https://openreview.net/forum?id=jBatISjqSn&noteId=q9Vk4CIUyJ) | 70 | substantive | Translates a representation claim into measurable selection questions and requests additional outcomes. The update does not address circularity in the diversity measure. |
| [doHz](https://openreview.net/forum?id=jBatISjqSn&noteId=BkaAwqsDAc) | 70 | substantive | Asks whether the learner's prior knowledge changes filtering and elicits a cheap clustering comparison. Initially confuses the two scoring functions. |

<!-- checked pages=1-22 reviews=all discussion=all -->
