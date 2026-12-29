# The Calibration Set Is in the Checkpoint — How Release Geometry Governs Membership Leakage in Post-Training Quantization

Coverage | Paper: pp. 1–24, all extracted text including references and appendices. The replies describe a later revision | Reviews: 3/3 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · lL0RG6hq8D](https://openreview.net/pdf?id=lL0RG6hq8D) · [Reject](https://openreview.net/forum?id=lL0RG6hq8D&noteId=j4aEfXaTOr)

## What does a small calibration set change?

The authors separate training privacy from the privacy of records used after the model is fixed. A release can preserve a value supplied by an individual record, an aggregate of several records, or a smooth shift in their collective distribution. These imply different kinds of membership evidence. [Proposition 1 and Tables 1–2, pp. 2–3](https://openreview.net/pdf?id=lL0RG6hq8D#page=2) describe eight software paths and tests on a subset. The manuscript starts from a corresponding public model, known recipe, released weights and a candidate record. [The ethics statement, p. 10](https://openreview.net/pdf?id=lL0RG6hq8D#page=10) distinguishes public benchmark experiments from observations about real deployments.

[Theorems 1–3, pp. 4–5](https://openreview.net/pdf?id=lL0RG6hq8D#page=4) separate an exact certificate under ideal continuous laws from the expected number of channels a record controls. With exchangeable records and a unique winner per channel, the latter is d/k for d channels and k records. The same expectation can cover very different fractions of people. [Appendix B, pp. 14–15](https://openreview.net/pdf?id=lL0RG6hq8D#page=14) discusses collisions and dependence. At d/k = 1, realized coverage is 0.55–0.58 versus about 0.63 for independent winners. [Table 14, p. 20](https://openreview.net/pdf?id=lL0RG6hq8D#page=20) supplies an unusually useful diagnostic. For a top-four mean at a nominal false-positive rate of 0.001, the theory predicts 0.096 detection versus 0.016 measured. Independently permuting channels across records holds their marginals fixed and changes that pair to 0.083 versus 0.073. This implicates dependence in the failed extrapolation.

## What each reviewer wanted to distinguish

* [H6eS](https://openreview.net/forum?id=lL0RG6hq8D&noteId=KV1W5AgeDl) valued the protocol, theoretical fit, transfer to probability calibration and incomplete protection from perturbation. They asked for evidence of private calibration in practice and empirical lower bounds on differential privacy loss. [The reply](https://openreview.net/forum?id=lL0RG6hq8D&noteId=PxBE0yAMQN) cites a camera-data release, a targeted search yielding 35 additional non-public calibration reports and two related clinical classifiers. It reports simultaneous 95% lower bounds on epsilon of 6.74–7.28 after 1% noise at delta of 10⁻⁶ for three targets. These are author-reported lower bounds under the tested conditions. They rule out certain stronger guarantees, establish no upper bound and give no population frequency.
* [ZFqq](https://openreview.net/forum?id=lL0RG6hq8D&noteId=oNlvyR096R) praised the scope and theory yet questioned dependence on the exact pre-quantization model and export details, particularly after fine-tuning, and the relevance of public calibration sets. [The reply](https://openreview.net/forum?id=lL0RG6hq8D&noteId=AmFyVUDHB7) varies checkpoint availability for the same fine-tuned Qwen exports. Released weights alone yield AUC 0.734 versus 0.751 with the exact model. The corresponding detection rates of 15.4% and 15.2% have unequal realized false-positive rates of 1.12% and 0.85%. The new evidence weakens one access assumption for specific known transforms. Output-only deployments remain outside the evidence. [ZFqq explicitly accepted the response](https://openreview.net/forum?id=lL0RG6hq8D&noteId=tAcKpsJCjn) and maintained a positive score.
* [3qdX](https://openreview.net/forum?id=lL0RG6hq8D&noteId=9PX4YVtge8) liked the overlooked problem but found the prose dense, doubted the stakes for small sets, suggested synthetic substitutes and asked what per-tensor means. [The authors](https://openreview.net/forum?id=lL0RG6hq8D&noteId=K1I6DJ8bZc) distinguish one pair of extrema per calibrated tensor from per-layer pooling across tensors. Smaller sets can raise individual exposure even as fewer people are involved. In five email draws, switching to independently generated calibration mail moved AUC for distinguishing the two original real-email groups from 0.754 to 0.484, with real-email loss changing by −0.013 nats/token. This tests removal of the original records and preservation of utility on one workload. It says little about privacy of the replacement data.

## What survives the decision

The [chair](https://openreview.net/forum?id=lL0RG6hq8D&noteId=ww2UUTdBl1) still saw restrictive assumptions and readability issues. The archived paper ends at Table 22, which compares corpora. Revised table references in the replies include a different Table 22 and Tables 26 and 30–31. Attribute those additions to the replies. [Table 19, p. 23](https://openreview.net/pdf?id=lL0RG6hq8D#page=23) names calibration data for just 185 of 642 relevant releases. Targeted examples establish existence and leave prevalence open.

For the textbook, split a risk claim into individual severity, fraction exposed, frequency of the prerequisite and cost of avoidance. Test each on its own denominator. [Tables 6–7, p. 18](https://openreview.net/pdf?id=lL0RG6hq8D#page=18) use 178,234 nonmembers for OPT. [Table 17, p. 23](https://openreview.net/pdf?id=lL0RG6hq8D#page=23) uses 2,000 for a different export. Zero observed errors has different resolution in each. A mitigation can erase the most visible symptom and leave residual evidence, so audit the broader outcome at the operating point that motivated the claim.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [H6eS](https://openreview.net/forum?id=lL0RG6hq8D&noteId=KV1W5AgeDl) | 60 | substantive | Checks what the surveyed checkpoints disclose about calibration data. The frequency of private use remains uncertain. |
| [ZFqq](https://openreview.net/forum?id=lL0RG6hq8D&noteId=oNlvyR096R) | 70 | substantive | Tracks which checkpoint and export details a user would need and revisits the assumptions after the reply. |
| [3qdX](https://openreview.net/forum?id=lL0RG6hq8D&noteId=9PX4YVtge8) | 50 | mixed | Raises the stakes for small sets and a synthetic alternative alongside wording and terminology questions. Little process evidence. |

<!-- checked pages=1-24 reviews=all discussion=all -->
