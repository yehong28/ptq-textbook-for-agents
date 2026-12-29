# Transferring Activity Prototypes for Zero-Shot Cross-City Mobility Generation

Coverage | Paper: pp. 1–22 of 22 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=049lqWfTaP#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=049lqWfTaP) · [Chair](https://openreview.net/forum?id=049lqWfTaP&noteId=M1rgFfy0JT) · [Reject](https://openreview.net/forum?id=049lqWfTaP&noteId=k9FPBdyqhJ)

## Which part of a journey crosses the city boundary?

SHAPE transfers an existing schedule. It copies the times and activity types of source check-ins and chooses new locations using a destination map and residential distribution (Eq. 1, p. 4). Shared grid embeddings align local businesses and amenities. A transformer encodes each activity in context and three rounds of residual finite scalar quantization produce three codes of 64 possibilities each. The first code selects an opportunity range relative to the last location. The decoder and a separate scoring rule choose a cell in that range (Algorithm 1, pp. 17–20). Here quantization defines a behavioral vocabulary.

The evaluation covers four directions among New York, California and Paris. The paper reports leading four of five metrics across all directions, with radius of gyration second in two (Table 1, p. 6). New York to Paris reaches 90.1% of an information-rich reference on origin–destination overlap but only 2.8% on the authors’ oriented jump-length score. Point-of-interest category matching reaches 265% and the authors attribute that result to renormalizing attraction using Paris counts (§4.3, p. 7).

## Where the claimed explanation breaks

[sp5N](https://openreview.net/forum?id=049lqWfTaP&noteId=VE2M0jfvI4) asks which metric supports the conclusion that prototype extraction drives performance. Removing placement drops overlap from 0.5806 to 0.3412. Removing prototype extraction leaves 0.4875, although jump-length divergence rises from 0.0292 to 0.1682 (Table 2, p. 9). Stages therefore help different outcomes. The generation fallback when placement is removed remains unclear. The reviewer requests scheduling baselines, tuning provenance and reconciliation of the hierarchy. Layer-specific semantic supervision is explicit on p. 19 and denied on p. 22. Layer 1 improves activity-type predictability by 0.835 bits versus 0.131 for jumps (Table 6, p. 21). Supervision targets alone cannot establish what is encoded.

[dmUD](https://openreview.net/forum?id=049lqWfTaP&noteId=YkQVc764es) asks for independent census inputs, point-of-interest provenance, transfer baselines, comparable generated cohort sizes and a run without the distance penalty. The home distribution comes from target training days (p. 5). Page 11 mentions target distance statistics while §4.3 treats target jump lengths as extra information. Their equivalence remains unverified. Equation 12 does use distance and a source-fitted exponent after candidate selection by opportunity. Dropping the exponent would isolate that dependence.

[z6Y8](https://openreview.net/forum?id=049lqWfTaP&noteId=03Bn8eYtSN) questions map access during training, selection bias, many fixed settings and duplicate references. Table 3 describes source-only training, while Algorithm 1 aligns both maps. The reviewer misreads Table 4 on p. 16. Paris has 20 **days** with more than ten check-ins and 205 **user histories** above that threshold. Apparent writing style provides no evidence about validity.

## What to retain

The [chair](https://openreview.net/forum?id=049lqWfTaP&noteId=M1rgFfy0JT) recommends [rejection](https://openreview.net/forum?id=049lqWfTaP&noteId=k9FPBdyqhJ) without a rebuttal. Separate availability of individual records from availability of statistics derived from them. For each outcome, state how much the inputs already determine, then compare learned codes with copied schedules and simple category rules under identical placement. A strong aggregate score can coexist with poor transfer of movement distances.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [sp5N](https://openreview.net/forum?id=049lqWfTaP&noteId=VE2M0jfvI4) | 70 | substantive | Compares two different stage removals against the paper’s main metric and cross-checks claimed semantics against probe bits. No rebuttal tests the proposed alternatives. |
| [dmUD](https://openreview.net/forum?id=049lqWfTaP&noteId=YkQVc764es) | 70 | substantive | Tracks target statistics across the protocol and oracle and proposes zeroing the distance exponent. The extent of overlap between those statistics is unresolved. |
| [z6Y8](https://openreview.net/forum?id=049lqWfTaP&noteId=03Bn8eYtSN) | 60 | mixed | Spots duplicate references and missing tuning analysis but misreads days as users. The reviewer suspects AI generation. The authors disclose AI assistance including translation, hypotheses and implementation on p. 10. Neither establishes a defect in the results. |

<!-- checked pages=1-22 reviews=all discussion=all -->
