# MQuant — Unleashing the Inference Potential of Multimodal Large Language Models via Full Static Quantization

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 16 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=2veex1oOtc#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=2veex1oOtc) · [Chair](https://openreview.net/forum?id=2veex1oOtc&noteId=MBN39HeiHG) · [Reject](https://openreview.net/forum?id=2veex1oOtc&noteId=ExpxrK2aAa)

## The missing column changed what counted as success

Visual and text tokens can have markedly different ranges. Table 1 (p. 2) illustrates the stakes. In the authors’ Qwen-VL test, clipping at .99999 versus using the full range drops TextVQA from 61.2 to 18.92 for visual tokens. Textual tokens move from 61.25 to 60.09. MQuant calibrates separate static scales (MSQ), then groups visual tokens together to avoid repeated irregular work (AIFS). Sections 4.2–4.3 also recenter vision layers for rotation and separate a Hadamard direction that concentrates a column’s mean. The first transformed coordinate equals the mean times the square root of dimension for the normalized transform. A Gaussian maximum approximation cannot guarantee that **only** this coordinate can grow on a particular matrix.

[zDjf](https://openreview.net/forum?id=2veex1oOtc&noteId=nJJwyvWkwF) questions the novelty and small speed advantage over static quantization. The [revised experiment](https://openreview.net/forum?id=2veex1oOtc&noteId=qMZn6Q9Vz0) pairs linear-layer prefill time on a three-image input with benchmark accuracy (Table 4, p. 9).

| Qwen2-VL-7B method | Seconds | TextVQA |
| --- | ---: | ---: |
| Dynamic per token | 1.253 | 84.32 |
| Static per tensor | 1.016 | 40.20 |
| MSQ | 1.085 | 84.32 |
| MSQ with AIFS | 1.017 | 84.32 |

[zDjf corrects the initial description and raises to six](https://openreview.net/forum?id=2veex1oOtc&noteId=qB5u5m1Ghy). Matching static speed while recovering dynamic accuracy is the result. MSQ supplies the recovery. Reordering saves another .068 seconds. The [chair](https://openreview.net/forum?id=2veex1oOtc&noteId=MBN39HeiHG) cites speed parity as a weakness. That understates the combined trade-off, although the independent novelty of each part remains debatable. The [SliceGPT distinction](https://openreview.net/forum?id=2veex1oOtc&noteId=vzCv5aVeS9) and [revised positioning](https://openreview.net/forum?id=2veex1oOtc&noteId=YJy1dRHndh) concern post-normalization. Table 9 classifies Qwen2-VL itself as pre-normalized. A direct test of this particular [novelty defense](https://openreview.net/forum?id=2veex1oOtc&noteId=YP6DWh9ybV) belongs on GLM-4V.

## What equivalence and speed measurements still require

[xqur](https://openreview.net/forum?id=2veex1oOtc&noteId=m6NN1LsSlf) asks whether token positions follow the permutation and whether batch size one hides mask costs. The [authors](https://openreview.net/forum?id=2veex1oOtc&noteId=k0lmHPrjfv) carry original position IDs with each token (Appendix A.1). Permute both axes of the causal mask too. Equation 9 deserves a boundary test because the inclusive visual interval in Eq. 7 has n − m + 1 tokens. The [extended experiment](https://openreview.net/forum?id=2veex1oOtc&noteId=oQteqiuBmQ) covers up to four sequences or three turns. Batch-four end-to-end time falls from 70.26 to 58.59 seconds versus BF16. A matched dynamic baseline and per-token output comparison would strengthen the evidence.

[FtkM](https://openreview.net/forum?id=2veex1oOtc&noteId=WuBmwOiX2R) secures [latencies](https://openreview.net/forum?id=2veex1oOtc&noteId=Aihw4sjh8q) and [signed-range clarification](https://openreview.net/forum?id=2veex1oOtc&noteId=lfGTZgxON3), asks for [arithmetic changes](https://openreview.net/forum?id=2veex1oOtc&noteId=wOQj7sGzaD) and [clarifies](https://openreview.net/forum?id=2veex1oOtc&noteId=h4uudo00Lo) after a [misunderstanding](https://openreview.net/forum?id=2veex1oOtc&noteId=UeVKbay9rq) that results should accompany claims. Following [revisions](https://openreview.net/forum?id=2veex1oOtc&noteId=aKh2aPnDgz), [the score rises again](https://openreview.net/forum?id=2veex1oOtc&noteId=xaCmVNoqwH). Still, Tables 3 and 10 show 16.45 to 6.50 G at 840², a 60.5% reduction. The reported 152.92% uses a different denominator. Table 7’s twofold linear decode gain also includes a custom kernel. [Gy4o](https://openreview.net/forum?id=2veex1oOtc&noteId=HoM5u23dyf) acknowledges limited familiarity and defers to other reviewers, prompting [no technical exchange](https://openreview.net/forum?id=2veex1oOtc&noteId=Ev42r7wLiS). Three favorable final ratings coexist with rejection.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [zDjf](https://openreview.net/forum?id=2veex1oOtc&noteId=nJJwyvWkwF) | 70 | substantive | Explicitly revises a static-versus-dynamic mix-up, credits reordering on seeing joint metrics and distinguishes the remaining novelty concern. Does not probe the end-to-end effect. |
| [xqur](https://openreview.net/forum?id=2veex1oOtc&noteId=m6NN1LsSlf) | 70 | substantive | Spots the positional condition for equivalence and constructs variable-batch and interleaved scenarios. No assessment of the added timing tests follows. |
| [FtkM](https://openreview.net/forum?id=2veex1oOtc&noteId=WuBmwOiX2R) | 70 | mixed | Pursues attribution and evidence placement through distinct score revisions and elicits latency ablations. The reviewer’s own example for percentage reduction also has a denominator problem. |
| [Gy4o](https://openreview.net/forum?id=2veex1oOtc&noteId=HoM5u23dyf) | 50 | superficial | Explicitly acknowledges limited quantization knowledge and anticipates relying on others. Offers no independent technical check. |

<!-- checked pages=1-23 reviews=all discussion=all -->
