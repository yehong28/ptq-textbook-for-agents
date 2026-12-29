# OneSearch — A Preliminary Exploration of the Unified End-to-End Generative Framework for E-commerce Search

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 9 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=eDh0K9YNoL#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=eDh0K9YNoL) · [Chair](https://openreview.net/forum?id=eDh0K9YNoL&noteId=gUmhZfCDrI) · [Reject](https://openreview.net/forum?id=eDh0K9YNoL&noteId=fkxW1CAsGu)

## Which version served the traffic?

OneSearch tries to replace a cascade of retrieval and ranking models with a generator of product identifiers. Keyword enrichment and three rounds of residual clustering capture shared semantics. Two optimized product-quantization codes describe what the clustering leaves out. The generator sees both recent and longer user histories and learns from a ranking model and user feedback (§2, pp. 3–6).

There is useful evidence for the tokenizer. In Table 7 (p. 15), adding residual codes lifts the independent coding rate from 68.08% to 91.91% and click recall at ten from .2844 to .3369. The production cascade still gets .3440. Table 8 shows that further lengthening the code can hurt. A same-length alternative encoding would separate the value of retaining residual information from the extra identifier capacity.

## Trace the performance and cost claims separately

[kUbD](https://openreview.net/forum?id=eDh0K9YNoL&noteId=SLBbP9y0n1) catches a configuration mismatch. In Table 4 the +3.22% order result includes reward-model reranking. The corresponding generator alone records −.69%. [The authors clarify](https://openreview.net/forum?id=eDh0K9YNoL&noteId=iM9KaHxVgE) that the live version uses the reward model for training only. They provide another four-week experiment with a single initial teacher fit. Its order gain goes from +1.10% in week one, marked nonsignificant, to +3.33% in week four. These are separate estimates.

[The reviewer presses again](https://openreview.net/forum?id=eDh0K9YNoL&noteId=Rq1MYwnws0) on reranking in the control, the unexpected gain in hit rate when ranking is removed, and how utilization relates to cost. [The authors](https://openreview.net/forum?id=eDh0K9YNoL&noteId=sIES7Fz9N9) describe both pointwise and listwise control stages. They define 24.6% as the remaining serving cost for equal daily views and report one twentieth the latency. Hardware, load distribution and cost breakdown remain unclear. [Their implementation reply](https://openreview.net/forum?id=eDh0K9YNoL&noteId=m31GrtWt9e) lists 256 clusters at level three where §A.4 lists 512.

[5bLT](https://openreview.net/forum?id=eDh0K9YNoL&noteId=MzH1BCwMZj) asks why use production as control and how to read opposite metric movements. [The reply](https://openreview.net/forum?id=eDh0K9YNoL&noteId=YPsOuwGwON) correctly notes a coverage versus ordering tradeoff. In Table 2 unranked order hits at **350** reach 75.75% versus 51.74% ranked, while reciprocal rank rises from 4.19% to 19.26% with ranking. A high hit rate alone would favor the variant with terrible online order volume.

[ofXQ](https://openreview.net/forum?id=eDh0K9YNoL&noteId=47EkDruo1Y) asks where the adaptation of existing retrieval methods fails. [The authors](https://openreview.net/forum?id=eDh0K9YNoL&noteId=zpQFuccIiH) identify broad requests lacking clear product intent, without quantifying them or stress-testing catalog size. [XXwD](https://openreview.net/forum?id=eDh0K9YNoL&noteId=8M9pJrNBkS) elicits [a missing relevance loss](https://openreview.net/forum?id=eDh0K9YNoL&noteId=1R9fz9ht1m) and [a clearer distinction from OneRec and GRAM](https://openreview.net/forum?id=eDh0K9YNoL&noteId=HnVVwWCEfn), then [reports raising the score](https://openreview.net/forum?id=eDh0K9YNoL&noteId=Wt387aKgQS).

## A narrower result readers can test

The [chair rejects](https://openreview.net/forum?id=eDh0K9YNoL&noteId=gUmhZfCDrI) on novelty, exposition and reproducibility. Page 10 promises code and weights upon publication. Data release remains conditional. Test the tokenizer's ability to distinguish similar items separately from live serving gains. Publish one row per actual deployment configuration with traffic window, training updates, online stages, uncertainty and costs.

Appendix A.1 denies generative-tool use including data construction. The response to XXwD describes language-model relevance labels. The boundary of that declaration needs clarification. It concerns the authors.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [kUbD](https://openreview.net/forum?id=eDh0K9YNoL&noteId=SLBbP9y0n1) | 80 | substantive | Tracks the reranking treatment through two exchanges and challenges GPU utilization as a stand-in for cost. A comparable serving breakdown still does not emerge. |
| [XXwD](https://openreview.net/forum?id=eDh0K9YNoL&noteId=8M9pJrNBkS) | 70 | substantive | Identifies a missing loss and tests the portability of specific design choices against adjacent systems. The follow-up credits clarification without independent replication. |
| [ofXQ](https://openreview.net/forum?id=eDh0K9YNoL&noteId=47EkDruo1Y) | 50 | mixed | Asks for failures and catalog scaling. The questions are pertinent but leave the test population unspecified. |
| [5bLT](https://openreview.net/forum?id=eDh0K9YNoL&noteId=MzH1BCwMZj) | 50 | mixed | Notes the tradeoff and asks about production controls. The cutoff is misstated and material repeats across fields, which says little about authorship. |

<!-- checked pages=1-18 reviews=all discussion=all -->
