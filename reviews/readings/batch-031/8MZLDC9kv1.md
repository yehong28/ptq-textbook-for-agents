# SOLM: SELF-ORGANIZING LATTICE MEMORY FOR LLM AGENTS
Coverage | Paper: archived extracted text pp. 1–15 of 15 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=8MZLDC9kv1) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=8MZLDC9kv1&noteId=SqtwR53Iph)

## Which missing memories come back

A rare message can closely match a query while its cluster centroid ranks too low to survive top-down retrieval. [Sections 3.1–3.5, pp. 3–5](https://openreview.net/pdf?id=8MZLDC9kv1#page=3) propose two remedies. Split unusually heterogeneous clusters using a decayed measure of new members' distances from their old centroid. After ingestion, connect similar clusters in different branches, prioritizing high-error nodes and combining similarity and heterogeneity ranks. A beam that survives at one branch can now reach another. Optional per-message importance scoring creates another shortcut directly to selected leaves. The quantization error here is cluster distortion in embedding space. No weights are quantized.

[Table 1, p. 7](https://openreview.net/pdf?id=8MZLDC9kv1#page=7) gives the cleanest comparison. At beam five and five returned memories, weak links raise regular-question accuracy from 68.6% to 74.0% on LongMemEval-S. The paper reports three runs and a paired majority-vote test on 470 questions. The 30 abstention cases stay at 83.3%. The authors attribute run variance to the generator and judge. Repetition gives little information about sensitivity to message order or a different embedding checkpoint.

## What the reviewers recovered from the appendix

[mowi](https://openreview.net/forum?id=8MZLDC9kv1&noteId=M59puTAP6s) flags the sparse treatment of earlier clustering and indexing work, a schematic lacking an actual recovered example, limited benchmark breadth and a stronger confound than generator choice. [Section 4.2, p. 6](https://openreview.net/pdf?id=8MZLDC9kv1#page=6) removes the cross-encoder from flat retrieval. [Table 3, p. 7](https://openreview.net/pdf?id=8MZLDC9kv1#page=7) supplies SOLM 1,381 versus 1,168 tokens, about 18% more. The reported 76.0 versus 66.7% therefore compares two pipelines. The same reviewer catches two accounts of tuning. Section 4.3 emphasizes intuition and possible minor adjustments, whereas [Appendix A.3, p. 13](https://openreview.net/pdf?id=8MZLDC9kv1#page=13) explicitly mentions manual exploration on evaluation data. A fresh split, named embedding checkpoint, timed online maintenance and message-level evidence would all help.

[LJkF](https://openreview.net/forum?id=8MZLDC9kv1&noteId=ZV9Yn0pilc) separates the weak-link result from evidence for the whole system. [Table 4, p. 8](https://openreview.net/pdf?id=8MZLDC9kv1#page=8) compares Gemini generation against mostly GPT-4o-mini results from other papers. Neither splitting nor total cost is validated. The larger retrieval task makes the cost objection concrete. Scoring the full 500 histories would take an estimated 2.45 million Qwen calls. [Table 5, p. 9](https://openreview.net/pdf?id=8MZLDC9kv1#page=9) uses only 120 non-abstention questions, changes depth and disables the shortcut. The 83.6% result has no competing system under the same conditions. [Table 7, p. 13](https://openreview.net/pdf?id=8MZLDC9kv1#page=13) separately reports a 347/470 tie hiding 28 changed verdicts when shortcut creation is disabled. The scoring call still runs there, so it supplies no timing comparison.

[P9b8](https://openreview.net/forum?id=8MZLDC9kv1&noteId=pKNVOxgmpY) proposes flat top-25 plus the same reranker for five outputs and a wider beam at matched cost. [Table 8, p. 14](https://openreview.net/pdf?id=8MZLDC9kv1#page=14) supports that concern. Without links, 161/500 queries at beam five fail to surface ten candidates. Beam ten without links already gets 90.8% session Recall@5 versus 91.3% with links at beam five. These use a different reranking pool from Table 1. Session hits do not certify retrieval of the answer-bearing message, and adding candidates can displace a previous winner after reranking. The claim that preference failures all arise during generation is premature. Even Tables 2 and 3 disagree on preference accuracy, 46.7 versus 52.2%, for a purportedly identical condition.

[P9b8's mathematical objection](https://openreview.net/forum?id=8MZLDC9kv1&noteId=pKNVOxgmpY) also holds. [Appendix A.6, p. 15](https://openreview.net/pdf?id=8MZLDC9kv1#page=15) divides by the limiting centroid norm, requiring positive limiting coherence. Relative error thresholds impose no cardinality cap, and top clusters never split. Updating an existing child needs its old contribution removed and descendant counts respected to preserve the alleged flat mean. The insertion equation leaves that case unclear.

## Verdict and transfer

[The chair](https://openreview.net/forum?id=8MZLDC9kv1&noteId=ivtS5A7sSY) identifies the missing flat reranking control as central and describes a response and unchanged scores. The archive contains neither that response nor separate follow-ups. The promised full larger-benchmark extension cannot be checked here. [Appendix A.7](https://openreview.net/pdf?id=8MZLDC9kv1#page=15) discloses author use of Claude for editing, verification and code.

For PTQ candidate search, log how often the best high-precision option was pruned, whether a second path recovered it and whether the final scorer selected it. Compare with simply widening the shortlist under the same measured compute budget.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [mowi](https://openreview.net/forum?id=8MZLDC9kv1&noteId=M59puTAP6s) | 70 | substantive | Reconciled context lengths, reranking, evaluation-set tuning and the gap between session and message evidence. Gives no quantified deployment control. |
| [LJkF](https://openreview.net/forum?id=8MZLDC9kv1&noteId=ZV9Yn0pilc) | 60 | substantive | Connected the default scoring cost to disabling the mechanism in the larger task. The matched complete comparison remains only a proposal. |
| [P9b8](https://openreview.net/forum?id=8MZLDC9kv1&noteId=pKNVOxgmpY) | 80 | substantive | Cross-checked two inconsistent tables, identified a missing positivity condition and constructed a wider-beam control. No archived follow-up resolves the discrepancies. |

<!-- checked pages=1-15 reviews=all discussion=all -->
