# Internalizing Dense Recommendation Knowledge for Generative Recommendation via Progressive Transfer

Coverage | Paper: pp. 1–26 of 26 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 15 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=p8U1qWYmG2#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=p8U1qWYmG2) · [Chair](https://openreview.net/forum?id=p8U1qWYmG2&noteId=tXoov5YnCD) · [Reject](https://openreview.net/forum?id=p8U1qWYmG2&noteId=o5Zdl5jcqm)

## Does a generative recommender need to win twice?

DEGET asks if a dense recommender can become a better generator of discrete item identifiers. First train an item projector and history encoder by ranking against the full catalog. Freeze them, use residual quantization plus collision tokens to assign semantic IDs (SIDs), then teach the decoder to emit these IDs given dense histories. Finally adapt encoder and decoder together. History now consists of SID embeddings plus the corresponding frozen dense item vectors. Only the output search is purely generative (pp. 4–6, Appendix B). Appendix C explains why unique identifiers preserve target information. Its argument for adding vectors conditions on a known token before normalization. Neither argument guarantees an accurate ranker.

Keeping other tokenizers fixed while transferring the dense knowledge still improves generative performance (Table 1, p. 7). Even decoder-only RPG benefits (Table 10). Yet Figure 5 shows near parity with the dense precursor on NDCG@20 while only 48.3% of top-20 recommendations coincide. A system designer considering replacement needs a second comparison.

## Price the alternative

[NFyW](https://openreview.net/forum?id=p8U1qWYmG2&noteId=PaUzS5miOj) points to the precursor's strength, orchestration costs and continuously arriving items. The [new results](https://openreview.net/forum?id=p8U1qWYmG2&noteId=fIjHdgARZM) add self-distillation on the older datasets, changing the recipe. [The practical reply](https://openreview.net/forum?id=p8U1qWYmG2&noteId=qNRbs3U2ly) correctly separates encoding new content from reliably generating its unseen SID. The latter remains untested, despite the [follow-up](https://openreview.net/forum?id=p8U1qWYmG2&noteId=hhnHqyrVeB) and [final inquiry](https://openreview.net/forum?id=p8U1qWYmG2&noteId=x2kWtsgxkB). Table 9 documents inference close to TIGER on Beauty, with no direct dense precursor cost.

[pCZ7](https://openreview.net/forum?id=p8U1qWYmG2&noteId=A2QOle2P2J) counts six of twelve Table 2 cells without a win over dense despite highlighting, and asks about full-catalog scaling, projector supervision and matched training. [The authors concede the error](https://openreview.net/forum?id=p8U1qWYmG2&noteId=FDzPisWGQ9). On 2023 data the generator wins all twelve comparisons, though domain shifts alongside scale. Sampled negatives have mixed effects. [The five-layer projector learns from matching gradients](https://openreview.net/forum?id=p8U1qWYmG2&noteId=SxupjmDU34). Including tokenization and validation, Beauty training takes 73.74 minutes against TIGER's 89.32 on one L40. More stages can still take less time. This convergence comparison leaves equal-budget attribution open. Despite [transfer examples](https://openreview.net/forum?id=p8U1qWYmG2&noteId=LjqyfG13FX), [pCZ7 holds](https://openreview.net/forum?id=p8U1qWYmG2&noteId=5GvaQzbFpp) on complexity and novelty without identifying redundant prior work when [pressed](https://openreview.net/forum?id=p8U1qWYmG2&noteId=iNEJwnCYNC) [again](https://openreview.net/forum?id=p8U1qWYmG2&noteId=Thk398tioz).

## A component can help even when its diagnosis fails

[pgeE](https://openreview.net/forum?id=p8U1qWYmG2&noteId=COefPuX2aF) asks for joint tuning with dense histories. Table 2's earlier stage freezes the encoder. [The new test](https://openreview.net/forum?id=p8U1qWYmG2&noteId=gTMsSm9Bj4) gives Beauty NDCG@10 of .0454 with one dense vector and .0433 with repeated vectors versus .0483 with combined inputs. Sports ties the first alternative. After a [UniGRec comparison](https://openreview.net/forum?id=p8U1qWYmG2&noteId=3y4hQQUo9z) and [follow-up](https://openreview.net/forum?id=p8U1qWYmG2&noteId=OoB10F2iIt), [pgeE raises 1 to 2](https://openreview.net/forum?id=p8U1qWYmG2&noteId=LJkb4SHQmg) while challenging the [three proposed gaps](https://openreview.net/forum?id=p8U1qWYmG2&noteId=OznGgDY98J). Figure 6 removes inputs and reuses a stale scoring head. The [authors clarify their motivation](https://openreview.net/forum?id=p8U1qWYmG2&noteId=nTw5zreAGV) and [probe trained TIGER](https://openreview.net/forum?id=p8U1qWYmG2&noteId=HeUw00VzIT) by matching pooled vectors. Failure of this untuned readout establishes limited direct accessibility. Fit identical probes on frozen representations before inferring missing preference information. The [chair](https://openreview.net/forum?id=p8U1qWYmG2&noteId=tXoov5YnCD) retains novelty, complexity and consistency concerns. New revision tables are outside this extraction. Page 10 reports ChatGPT proofreading.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [NFyW](https://openreview.net/forum?id=p8U1qWYmG2&noteId=PaUzS5miOj) | 60 | mixed | Locates a competitive precursor and cold-start risk but assumes a deployment advantage for TIGER without a dynamic comparison. |
| [pCZ7](https://openreview.net/forum?id=p8U1qWYmG2&noteId=A2QOle2P2J) | 70 | substantive | Audits table highlighting and separates extra training from mechanism. The follow-up weighs sampled results but leaves the novelty objection unspecified. |
| [pgeE](https://openreview.net/forum?id=p8U1qWYmG2&noteId=COefPuX2aF) | 80 | substantive | Identifies a missing joint-tuning control, accepts the resulting comparisons and isolates a remaining readout confound. The final probe receives no further assessment. |

<!-- checked pages=1-26 reviews=all discussion=all -->
