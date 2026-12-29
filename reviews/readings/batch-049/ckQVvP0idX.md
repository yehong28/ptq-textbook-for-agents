# BioBlobs — Differentiable Graph Partitioning for Protein Representation Learning

Coverage | Paper: pp. 1–15 of 15 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=ckQVvP0idX#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=ckQVvP0idX) · [Chair](https://openreview.net/forum?id=ckQVvP0idX&noteId=ro0P1kPM6z) · [Reject](https://openreview.net/forum?id=ckQVvP0idX&noteId=Q9dn8f1uEI)

## What did quantization add to the evidence for interpretation?

BioBlobs makes two separable claims. A learned grouping of a graph can support classification, and a discrete vocabulary of groups can make predictions interpretable. Sections 2.3–2.5 present assignments, vector quantization and attention scores. The description of a partition on p. 2 implies a complete cover. Algorithm 1 on p. 14 permits early termination and Figure 2's caption explicitly identifies unassigned nodes. The authors also describe a disconnected region in §3.2. The abstract's broader interpretation needs qualification even before looking at the benchmarks.

Table 2 (p. 7) reports four runs. The difference between the two stages for the GO metric is .669 to .817 on the random split but .525 to .528 on the structural split. The latter increment is about the size of the final model’s run-to-run standard deviation. This is descriptive evidence of split sensitivity. The table lacks paired differences for a significance test. Moreover the second stage includes additional training and changes several objectives (pp. 6, 13). Attributing the full increment to quantization is unwarranted.

## Four accounts of what is missing

[hPga](https://openreview.net/forum?id=ckQVvP0idX&noteId=v1tqVs1PRL) asks whether the fixed caps limit coverage on larger inputs, whether code entries correspond to meaningful categories, and how much attention contributes. Broader comparisons and robustness to disorder also remain open. The review's favorable assessment of interpretation exceeds the evidence it subsequently asks to see.

[MFGX](https://openreview.net/forum?id=ckQVvP0idX&noteId=5C3LPndQaB) distinguishes variation in inference-time assignments from the score variation across trained models. Even identical predictions could come with very different explanations. The reviewer also identifies missing hard-partition controls, simpler fusion, other encoders and vocabulary sensitivity. Relative computational efficiency is asserted without timing data.

[Ezq6](https://openreview.net/forum?id=ckQVvP0idX&noteId=2eCY8ixCoh) values the combination but questions why explicit grouping is necessary given existing geometric models. A single benchmarking suite constrains generalization and asymptotic analysis cannot give observed overhead. Table 2 does include DiffPool despite the narrower baseline list in the weaknesses.

[Utcj](https://openreview.net/forum?id=ckQVvP0idX&noteId=rJTKBOP4Y3) asks about stability, code occupancy, independent interpretation, other settings and large-input cost. The review credits a binding benchmark and code usage ablations that the tables do not establish. The distinction between including a codebook and measuring its utilization is especially important.

## A reusable standard

A model can earn credit on accuracy without demonstrating that its internal categories recur, remain stable or explain its decisions. Table 2 measures prediction. The text accompanying Figure 2 discusses two successes and one failure. Neither establishes that the same code carries the same meaning across cases. The [chair](https://openreview.net/forum?id=ckQVvP0idX&noteId=ro0P1kPM6z) cites low reviews and no rebuttal, without prioritizing any individual concern.

Appendix A discloses author use of language models for coding, writing and figures. That declaration says nothing about reviewer assistance.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [hPga](https://openreview.net/forum?id=ckQVvP0idX&noteId=v1tqVs1PRL) | 60 | mixed | Contrasts fixed coverage limits with the breadth of the claim and distinguishes code semantics from attention. Initially treats interpretability as established. |
| [MFGX](https://openreview.net/forum?id=ckQVvP0idX&noteId=5C3LPndQaB) | 70 | substantive | Isolates randomness within a single inference from variability across runs and names missing controls. Efficiency claim lacks timings. |
| [Ezq6](https://openreview.net/forum?id=ckQVvP0idX&noteId=2eCY8ixCoh) | 60 | mixed | Checks the gap between asymptotic and measured costs and asks what grouping contributes. Its baseline inventory is inconsistent. |
| [Utcj](https://openreview.net/forum?id=ckQVvP0idX&noteId=rJTKBOP4Y3) | 50 | mixed | Useful questions about assignment overlap and occupancy coexist with unsupported descriptions of the tests. These errors alone cannot identify authorship. |

<!-- checked pages=1-15 reviews=all discussion=all -->
