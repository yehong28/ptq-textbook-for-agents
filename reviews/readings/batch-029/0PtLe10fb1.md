# The Update Bottleneck — Re-examining Joint Training for Semantic-ID-Based Generative Recommendation

Coverage | Paper: pp. 1–16 of 16 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 12 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=0PtLe10fb1#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=0PtLe10fb1) · [Chair](https://openreview.net/forum?id=0PtLe10fb1&noteId=qFTDabVA2X) · [Reject](https://openreview.net/forum?id=0PtLe10fb1&noteId=ZVtNTMxT0z)

## Can a real disruption explain the final loss?

The authors ask whether a recommender’s training signal improves the discrete item identifiers it learns to predict. Their audit of a released DIGER path finds the recommendation loss disconnected from the tokenizer even while the tokenizer’s own losses can update it. Their modification passes gradients through a straight-through estimator and uses projected codebook vectors as embeddings (pp. 3–4, 13). On five Amazon categories, this modified system improves Beauty NDCG@10 from 0.0394 to 0.0405 without a statistically detectable Recall@10 gain. The four remaining categories lose 7.8–15.7% relative recall (Tables 1–2, p. 5).

A fixed recommender with independent embeddings cannot see tokenizer changes that preserve every input and target ID. Equation 5 bounds the immediate loss change from reassignments in terms of embedding displacement weighted by exposure, including target changes (pp. 6–8, 16). Two details matter. This bound has no sign. The main tied system has another pathway because a vector can move while its ID stays put.

## Three controls that revise the interpretation

[oybA](https://openreview.net/forum?id=0PtLe10fb1&noteId=BzYtgM2BzX) asks for untied experiments on a losing dataset. With [separate tuning](https://openreview.net/forum?id=0PtLe10fb1&noteId=NEo96Nc75e), the [new Toys comparison](https://openreview.net/forum?id=0PtLe10fb1&noteId=Ko5QoRizZ4) gives NDCG@10 of 0.0353 with independent embeddings whether recommendation gradients reach the tokenizer or stop there, versus 0.0351 for two-stage training. Tying gives 0.0338 with the gradient and 0.0323 without. On Beauty the tied gain survives blocking the gradient. Intervals against two-stage do not establish equivalence or directly test every on/off difference. [Fixed IDs with moving tied vectors](https://openreview.net/forum?id=0PtLe10fb1&noteId=ELzgOpBRew) yield nearly unchanged outcomes. [Epoch logs](https://openreview.net/forum?id=0PtLe10fb1&noteId=ogcLeJUgQR) reveal repeated changes invisible in Table 4.

[QQdS](https://openreview.net/forum?id=0PtLe10fb1&noteId=d7bO1gV3c5) distinguishes the quality of the final IDs from the cost of adapting to them. The [fresh-recommender experiment](https://openreview.net/forum?id=0PtLe10fb1&noteId=5E0NGEViXk) gives 0.0389 on final versus 0.0388 on original Beauty IDs, leaving this test open on Toys. The reply also corrects Appendix C.1. Training and evaluation consume the same stored Sinkhorn-balanced table. The nearest-neighbor description on pp. 4 and 14 is superseded. The [tuned comparisons](https://openreview.net/forum?id=0PtLe10fb1&noteId=4IVyKthaB9) and [grid](https://openreview.net/forum?id=0PtLe10fb1&noteId=uGJikAjdXh) cover two datasets. [Immediate checks](https://openreview.net/forum?id=0PtLe10fb1&noteId=kmZtrm59sI) show validation loss rises at 93% of Toys refreshes with either embedding interface, most sharply in the untied system that ends close to baseline.

[DJq4](https://openreview.net/forum?id=0PtLe10fb1&noteId=eTsf7CuNqx) asks for retuning, encoder unfreezing, a common embedding backbone and direct manipulation of stability. The [authors](https://openreview.net/forum?id=0PtLe10fb1&noteId=ZeW8G10Lnj) report the same two-dataset study and [describe ID collapse](https://openreview.net/forum?id=0PtLe10fb1&noteId=eF5OVRtSdw) when training the encoder. [Switching Beauty to Qwen embeddings](https://openreview.net/forum?id=0PtLe10fb1&noteId=wzxb9OWfJR) reverses its advantage. Changing refresh frequency leaves similar final accuracy. The [general reply](https://openreview.net/forum?id=0PtLe10fb1&noteId=LwkR0n001m) also withdraws the proposed benefit of delay after tuning.

## What to retain

The [chair](https://openreview.net/forum?id=0PtLe10fb1&noteId=qFTDabVA2X) recommends [rejection](https://openreview.net/forum?id=0PtLe10fb1&noteId=ZVtNTMxT0z). A controlled spike at the update establishes immediate disruption. Explaining final quality requires measuring recovery before the next disturbance and demonstrating that changing disturbance frequency changes the eventual outcome. That second prediction remains unsupported.

The authors disclose AI assistance with framing, design feedback, writing and code review on p. 10.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [DJq4](https://openreview.net/forum?id=0PtLe10fb1&noteId=eTsf7CuNqx) | 70 | substantive | Identifies the content-backbone difference and asks for a common-backbone test that reverses the positive exception. No follow-up evaluates the sparse reporting of that reversal. |
| [QQdS](https://openreview.net/forum?id=0PtLe10fb1&noteId=d7bO1gV3c5) | 70 | substantive | Checks which assignment supplies each training input and distinguishes final code quality from adaptation. The proposed fresh-start test remains incomplete on a losing dataset. |
| [oybA](https://openreview.net/forum?id=0PtLe10fb1&noteId=BzYtgM2BzX) | 70 | substantive | Uses the untied lemma’s assumptions to request both a failure-side gradient control and fixed identifiers with trainable vectors. A fixed identifier still permits continuous drift. |

<!-- checked pages=1-16 reviews=all discussion=all -->
