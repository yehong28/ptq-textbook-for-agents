# TAQI and the price of choosing a different frozen backbone

Coverage | Paper: pp. 1–28 of 28 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 11 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=7AWQLrUQ0R#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=7AWQLrUQ0R) · [Chair](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=bxE7an1EsA) · [Reject](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=WPEiIMmcKO)

## The target and the available signal

A rank-limited adapter can repair only some differences between the frozen base and the task target. Changing the base shifts the reachable family. Even two equivalent initial products can evolve differently when their factors are rescaled. Equation 2 (p. 4) defines the desired performance after a finite training budget. Proposition 1 (p. 5) gives a counterexample to reconstruction optimality.

TAQI still reconstructs pretrained weights. It weights input second moments by squared output-gradient norms on task examples, matches traces, then mixes with general activation statistics. The mixture determines both a low-rank basis and the metric for a joint scan over integer codes and continuous correction coordinates. Equation 8 bounds local first-order perturbation energy at the reference model. Equation 11 discounts errors the correction can absorb. Neither estimates the final task risk without further assumptions. Appendix E.4 (p. 27) also freezes an output mask during training, so the full protocol changes which outputs can adapt.

## What changed in discussion

* [6oYD](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=RhPHRagsom) questioned the motivating precision comparison and asked whether merely using in-domain data explains the gains. Figure 1 (p. 2) changes precision and uses mathematically coupled axes. The [matched in-domain comparison](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=a7ZwIDNQtr) is stronger. Weighting the same 128 examples with selection disabled improves all three Granite metrics at four bits. The [selection checks](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=a1QsQnOhyf) reveal 100% acceptance on two-bit Qwen3.5-0.8B, ruling out the gate there. The Granite mask comparison changed generation batching, and the tuned baseline was plain GPTQ+LoRA, leaving GPTQ-intrinsic tuning open. [6oYD held the score](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=P3WUfWjr5y).
* [Zboa](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=pV4ClZU9Ik) questioned the proxy, novelty and single runs. The [method reply](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=gQPaoxGJi1) distinguishes dense input correlations from a parameter-diagonal Fisher. [More baselines and a factorial](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=acTah6WFLf) favor applying task geometry to both basis and scan on Granite, with only 0.007 QASPER points over basis alone. [Three-seed results](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=KOSQPG1ffj) compare against task-Fisher LQ-LoRA. They do not replicate Table 1's original 15 of 18 count against GPTQ-intrinsic.
* [eYUc](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=CBcHpTnDtg) challenged sharing costs, Fisher equivalence, settings and two-bit validity. The [export](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=nYa4x2aV2i) costs 69.04 MB per additional Granite task versus 12.912 MB for the adapter alone. The [Fisher comparison and sweeps](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=2V3prSX9lA) and [4B runs](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=umLHVmxVVL) strengthen the method. The [answer counts](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=olqATgZLkn) overturn one apparent win. TAQI answered A on all 1,273 two-bit 0.8B MedQA items. The reviewer [withdrew the equivalence claim but retained weak rejection](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=1FoUgqsI8j). A [late reply](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=ZwPwCXSe7l) adds 7B single runs and three-seed gains for a shared multitask Granite initializer on two tasks.

## What survives rejection

The [chair](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=bxE7an1EsA) asked for equal storage. Equal rank isolates the effect of changing initialization under a fixed adapter design. For a multi-task deployment, give a shared backbone enough extra adapter capacity to use the same incremental bytes and compare performance as task count grows. Retain the single-workflow case separately, where there is no foregone sharing.

## What the supplement changes

Appendix D.4 (p. 25) discloses that the supposedly worse reconstruction is already better on the task before either candidate takes a step. The example separates objectives. A reversal caused by optimization would require a different construction. In the diagnostic (§B, pp. 18–20), 17,196 valid token positions yield a gradient-weight effective sample size of only 28.519 in layer 6. That concentration statistic belongs to a simplified probe. The actual initialization keeps at most 32 qualifying positions per example per layer (§E.1, p. 26). Measure concentration again there and redraw examples to check how much of the performance advantage depends on a handful of tokens.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [6oYD](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=RhPHRagsom) | 60 | substantive | Identifies the data and precision confound in the motivation. The acknowledgment gives little detail about how it was resolved. |
| [Zboa](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=pV4ClZU9Ik) | 50 | mixed | Proxy validity and replication matter, but the broad requests provide limited evidence of independent checking. |
| [eYUc](https://openreview.net/forum?id=7AWQLrUQ0R&noteId=CBcHpTnDtg) | 70 | substantive | Checks task-specific sharing costs and explicitly narrows the remaining advantage in light of the new comparison. |

<!-- checked pages=1-28 reviews=all discussion=all -->
