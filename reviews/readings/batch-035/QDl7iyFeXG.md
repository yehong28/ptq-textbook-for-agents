# Role-Factorized Semantic IDs: Diagnosing and Mitigating Information Loss in Generative Recommendation
Coverage | Paper: archived extracted text pp. 1–14 of 14 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 2 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=QDl7iyFeXG) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=QDl7iyFeXG&noteId=LDgfMUnwma)

## Which source can the decoder recover?

[Sections 3–4](https://openreview.net/pdf?id=QDl7iyFeXG#page=3) ask whether two item neighborhoods can share a short code. A product's description and its users can imply different neighbors. Project and normalize text and interaction embeddings, predict behavior from content with ridge regression, normalize the residual and fit separate residual quantizers by mini-batch k-means. Place content first, residual behavior last, and fix that four-token identifier for histories and targets. A downstream Transformer scores the next item autoregressively. Four 256-way positions keep the nominal budget at 32 bits.

The preliminary Beauty study measures CKA on **learned input embeddings**. Content and behavior alignment rise from 0.1640 and 0.0749 for joint encoding to 0.1769 and 0.1017 with one content and three behavior positions. [Appendix A](https://openreview.net/pdf?id=QDl7iyFeXG#page=13) specifies parallel prediction heads here. The [main experiment](https://openreview.net/pdf?id=QDl7iyFeXG#page=6) instead uses an autoregressive model, 50,000 contexts per domain and 1,000 sampled negatives. [Table 3](https://openreview.net/pdf?id=QDl7iyFeXG#page=7) gives Beauty NDCG@10 of 0.1409 for fusion, 0.1740 for split codes and 0.1848 after residualization. [Tables 4–5](https://openreview.net/pdf?id=QDl7iyFeXG#page=8) favor two positions per source on Beauty and Sports and content-first ordering everywhere. Allocation on Toys is close.

## The reviewers changed the interpretation twice

[Q5cj](https://openreview.net/forum?id=QDl7iyFeXG&noteId=gVkTkiOWKC) questioned novelty against GenSAR, FlexCode, EAGER and DiscRec, the candidate set, duplicate scores and one training seed. [The reply](https://openreview.net/forum?id=QDl7iyFeXG&noteId=9HW9RfvpBT) invokes a single stream with fixed content-first roles, adds three of those baselines, reports 0.10–0.15% fewer unique codes than catalog items, assigns average tied ranks and supplies three RF-SID runs. The large reported collapse of the authors' FlexCode reproduction limits that comparison. [Q5cj's follow-up](https://openreview.net/forum?id=QDl7iyFeXG&noteId=btN34Z7CDE) credits partial progress, retains the novelty objection and says the revision still lacks the expanded tests. That last claim concerns a revision outside this manuscript record.

Check the authors' own full-catalog table. On Beauty, RF-SID at .008998 NDCG@10 trails CCFRec at .009700 **and MQL4GRec at .009350** among semantic identifiers, despite the reply naming only CCFRec as an exception. BERT4Rec reaches .009596. RF-SID leads on Sports and Toys. Exhaustive candidate scoring changes the ordering and still leaves beam-search retrieval untested.

[vaa6](https://openreview.net/forum?id=QDl7iyFeXG&noteId=jYeV7xhhQd) suggests easy negatives favor a content prefix, flags missing EAGER, DiscRec and UNGER comparisons, asks about uniqueness and train-only SASRec data, and distinguishes a two-position probe from joint information recovery. No dedicated response appears. Other replies clarify ties and ridge settings. The behavior teacher's interaction cutoff and within-prefix discrimination deserve a direct check.

[NsMA](https://openreview.net/forum?id=QDl7iyFeXG&noteId=gay4misx8a) accepts the fixed-budget comparison and isolates separation before adjustment in all three ablations. The reviewer requests the actual fusion operation, a ranking comparison to Concat-RQ and UNGER, full-position reconstruction and repeated runs given small ID-based margins. [The answer](https://openreview.net/forum?id=QDl7iyFeXG&noteId=OfJTs4wulU) gives frozen random 128-dimensional projections, a ridge penalty of 0.001 and average fusion. It reports RF-SID beating Concat-RQ on all nine dataset–seed pairs. But it describes a learnable tokenizer trained for 80 epochs versus the submitted [k-means procedure](https://openreview.net/pdf?id=QDl7iyFeXG#page=5), and modifies UNGER. The four-token MLP favors RF-SID for content and UNGER for behavior. It also changes the targets, metric and probe from [Appendix C](https://openreview.net/pdf?id=QDl7iyFeXG#page=14), which used two-token linear reconstruction of adjusted behavior. Token count alone cannot explain that difference.

## What survives

[Section 6](https://openreview.net/pdf?id=QDl7iyFeXG#page=9) gives lower Gaussian squared error for separate coding when difference variance exceeds shared variance times two to the negative total rate. The fused code sees only the average, so its lost difference was removed upstream. This cannot settle optimal joint coding. The [chair](https://openreview.net/forum?id=QDl7iyFeXG&noteId=Lz73mfTYTO) cites novelty, ranking changes and implementation drift. The authors disclose literature and editing assistance on [p. 10](https://openreview.net/pdf?id=QDl7iyFeXG#page=10).

For PTQ, transfer the diagnostic. Freeze the encoder, vary which positions a fixed probe sees, and vary the difficulty of the competing candidates independently. A useful local code can still lose among nearly identical alternatives. In this case exact within-prefix retrieval would distinguish a good first routing choice from a good final ranking.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [Q5cj](https://openreview.net/forum?id=QDl7iyFeXG&noteId=gVkTkiOWKC) | 70 | substantive | Checks collisions and ranking protocol against catalog size and revisits both after new evidence. A shift in rankings alone cannot identify the source of the shift. |
| [vaa6](https://openreview.net/forum?id=QDl7iyFeXG&noteId=jYeV7xhhQd) | 60 | substantive | Connects negative sampling to a content prefix and asks whether the probes deny joint codes access to distributed information. The hard-negative explanation remains untested. |
| [NsMA](https://openreview.net/forum?id=QDl7iyFeXG&noteId=gay4misx8a) | 70 | substantive | Extracts the separation effect before residualization and distinguishes source accessibility from total loss. No follow-up addresses the changed tokenizer. |

<!-- checked pages=1-14 reviews=all discussion=all -->
