# BiDRN — Binarized 3D Whole-body Human Mesh Recovery

Coverage | Paper: pp. 1–13 of 13 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 10 author replies and 5 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=bxqfyKl4lQ#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=bxqfyKl4lQ) · [Chair](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=mHW7Ym8KEa) · [Reject](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=ScatINJ44a)

Also checked the [separate supplement](https://openreview.net/attachment?id=bxqfyKl4lQ&name=supplementary_material) pp. 1–9 in full extracted text including references and figure captions. Figures themselves were excluded.

## A cheaper variant changes the central lesson

BiDRN adapts Hand4Whole to single-image mesh regression. It passes floating features around individual binary convolutions, using pooling and channel operations to make shapes agree, and around whole blocks (Eqs. 7–11, pp. 5–6). Hardtanh avoids an all-positive sign after ReLU. The authors also binarize selected layers that locate hands and faces, retaining a floating prediction head. Training is from scratch.

Table 2c (p. 9) separates **the path from its precision**. With no block shortcut, EHF mean vertex error is 139.6 mm. With a binary shortcut it falls to 120.0 for just 0.03G extra equivalent operations. Full precision buys another 1.7 mm at 1.22G extra. That comparison changes the engineering default. Establish whether the hand failure illustrated in Fig. 8 recurs across subjects often enough to warrant nearly doubling the estimated cost. Also reconcile 120.0 with Table 3's 125.5 for an apparently similar binary shortcut and box predictor.

## Transfer has several meanings

[Ywt4](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=YLruai9l5D) asks whether the same blocks fit single-stage architectures. The [MultiHMR experiment](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=oLBwZMTzxy) reduces EHF PVE from 344.9 to 302.7 after 70k steps, with the original transformer replaced by ConvMixer. [Ywt4](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=d5NhMRWwRe) grants possible transfer to another prediction head while withholding credit for transfer to the original backbone. The [authors](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=EMxXPl8ERu) narrow scope to convolutions. The [chair](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=mHW7Ym8KEa) overlooks the partial evidence in saying none was provided. Ywt4's initial summary also labels vertex errors as joint errors and quotes the cost fractions for the plain binary baseline.

[kuYg](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=5WAQ9TnoXT) asks about duplicated convolutions and missing task-specific competitors. The [authors](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=MZPhivrYvP) explain concatenation of two complete local shortcuts, add full-precision examples, speculate about BoxNet overfitting and [clarify the prediction head](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=Vvvs0U36Xb). When competitors predict fewer body parts, [kuYg](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=aNM14VKaSh) proposes training a restricted version on the shared outputs. [Deferred](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=831j2zpQLi), this would test the common task with a cleaner denominator.

## A latency estimate survives under a stronger title

[fsnC](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=qjXnShj7OR) requests better-matched baselines and speed. The [MobileNet experiment](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=qcC3MhurgR) also changes the task to 2D keypoints. The [reviewer](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=bKyRvll2cx) presses on relevance and timing. [Input resolution](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=zafEWN01Ms) leaves [measurement unresolved](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=oWQGBU29G2). Page 7 weights binary storage by 1/32 and arithmetic by 1/64. The [supplement, §F and Table 8](https://openreview.net/attachment?id=bxqfyKl4lQ&name=supplementary_material#page=6), estimates 12.1 versus 54.8 ms using a published ARM benchmark because the authors lacked hardware. The caption suggests actual timing. [zufd](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=NbBv7F2dEp) [remains positive](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=bhV3qToky0) after the [newer BBCU comparison](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=wpunsCucDH), despite the missing video throughput test. Keep estimated arithmetic, estimated latency and measured end-to-end speed separate.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Ywt4](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=YLruai9l5D) | 70 | substantive | Separates evidence for another prediction head from evidence for transformer compatibility after the new test. Mislabels cost and accuracy columns in the original review. |
| [kuYg](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=5WAQ9TnoXT) | 70 | substantive | Proposes a concrete way to compare otherwise incompatible output spaces. This would answer only the common body task. |
| [fsnC](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=qjXnShj7OR) | 70 | substantive | Pursues the task change and timing ambiguity over two follow-ups. Understates the extent of the residual redesign. |
| [zufd](https://openreview.net/forum?id=bxqfyKl4lQ&noteId=NbBv7F2dEp) | 60 | mixed | Identifies a dated comparator set and asks for throughput under specified conditions. Accepts an unresolved video question and calls a 32 mm gap close. |

<!-- checked pages=1-13 reviews=all discussion=all -->
