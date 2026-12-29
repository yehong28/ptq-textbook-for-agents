# When Quantization Preserves Generation but Degrades Verification — A Frozen-Candidate Study across Model Scale

Coverage | Paper: pp. 1–10 of 10 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision only. Chair describes a rebuttal absent from the archived notes

[Manuscript](https://openreview.net/pdf?id=34MhzBZmew#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=34MhzBZmew) · [Chair](https://openreview.net/forum?id=34MhzBZmew&noteId=wMnnKYXj19) · [Reject](https://openreview.net/forum?id=34MhzBZmew&noteId=eY7fzqNzBZ)

## A replicated effect that disappeared

**The [chair](https://openreview.net/forum?id=34MhzBZmew&noteId=wMnnKYXj19) reports that correcting the verifier scoring pipeline eliminated the central Qwen2.5-7B degradation.** The archived manuscript predates that correction. Its original estimates explain why the case looked persuasive. They should be retired as evidence about quantization.

The authors separate two roles. Each model generates eight candidate answers per problem once at FP16. Every verifier variant then ranks exactly those answers by the difference of its Yes and No logits. The comparison fixes text and correctness labels within each model, while greedy problem solving is evaluated separately (§§3–4, pp. 3–5). This isolates the scoring side of a composite system. It does not isolate which part of that scoring implementation changed.

The original Table 2 (p. 6) reports generation on 300 problems changing from .467 to .473, and within-problem ranking on the 84 mixed-label problems from .698 to .411. The authors resampled whole problems, finding a 95% interval of −.374 to −.205 for ranking change. Two other compressed settings produced similar drops. This is exactly what makes the correction informative. Resampling estimates variability conditional on a functioning scorer. Agreement between libraries can survive a defect elsewhere in the common pipeline.

## Which concerns predicted a decisive test?

- [j4Lc](https://openreview.net/forum?id=34MhzBZmew&noteId=78vYApin7p) proposed two controls on the same saved inputs. Pass unmodified weights through the replacement layers to test whether changing the implementation alone moves the result. Score with the model’s native BF16 reference to check whether FP16 is anomalous. The reviewer explicitly tied a higher score to both controls preserving the original ranking. They also questioned overlap with the pilot, the corrected pool label in Table 1, unpinned checkpoint revisions, the weak 32B comparator and missing 3B NF4 metrics. The chair confirms a scoring correction. The archive cannot establish whether either proposed test identified the defect.
- [acWj](https://openreview.net/forum?id=34MhzBZmew&noteId=gejEz1z6hf) asked what verification adds to earlier evidence on behavior shifts under compression, why use one binary prompt and how the test would extend to open-ended generation. The protocol can quantify actual utility of reranking a fixed set. Here the external criterion covers extracted final answers, leaving open-ended quality and validity of intermediate reasoning untested. Table 1 (p. 5) also puts 232 of 2,400 records in a gold-parse failure category.
- [DHBD](https://openreview.net/forum?id=34MhzBZmew&noteId=tLMLLp2LFP) sought a stronger reference verifier, an explanation and reasoning before judgment, and questioned submission readiness. The Llama reference starts at .471 AUROC (p. 8), providing little opportunity to demonstrate loss of useful ranking. The [chair](https://openreview.net/forum?id=34MhzBZmew&noteId=wMnnKYXj19) separately confirmed format and disclosure issues.

## What remains worth teaching

Retain the frozen candidates and measure which **outcomes** a changed winner alters. Two valid answers can exchange places harmlessly. A switch from correct to incorrect costs one success. Report gains, losses and unchanged correctness separately. The chair says the new analyses documented changes in selection without resolving whether accuracy fell. The missing rebuttal leaves the corrected effect size unknown. A further detail for replication is that Eq. 3 awards half credit for ties, while Eq. 4 uses strict wins. With many ties a strict-win rate can fall below one half even under exchangeability.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [acWj](https://openreview.net/forum?id=34MhzBZmew&noteId=gejEz1z6hf) | 60 | substantive | Distinguishes verification from broader behavioral changes and questions dependence on the binary prompt. |
| [DHBD](https://openreview.net/forum?id=34MhzBZmew&noteId=tLMLLp2LFP) | 60 | mixed | Calls for a stronger reference and reasoning before judgment. The low starting AUROC makes this concrete, unlike the format objection. |
| [j4Lc](https://openreview.net/forum?id=34MhzBZmew&noteId=78vYApin7p) | 70 | substantive | Proposes passing the original weights through replacement layers to expose a change in implementation alone. The correction is only partly documented. |

<!-- checked pages=1-10 reviews=all discussion=all -->
