# LoopQuant — Loop-Aware Post-Training Quantization for Vision-Language-Action Models

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 6 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=AhG6FcJBHt#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=AhG6FcJBHt) · [Chair](https://openreview.net/forum?id=AhG6FcJBHt&noteId=xxmo4ybd7H) · [Accept](https://openreview.net/forum?id=AhG6FcJBHt&noteId=mMrZyXe94i)

## How much of the contribution fits in one line?

Each request to a vision-language-action model includes several denoising calls. A clipping threshold must cover both new calls and new observations. LoopQuant takes a 99.9th percentile over tokens per call, then maximizes over steps and frames per channel (Eqs. 2–3, p. 5). For weights it merges repeated normalized values before solving a weighted scalar clustering problem exactly at fixed row scales (pp. 5–6, 17). Packed weights are decoded for half-precision products. Page 10 discloses AI assistance for writing, literature, feasibility, experimental design and code. The separate code archive was not reviewed.

The [chair](https://openreview.net/forum?id=AhG6FcJBHt&noteId=xxmo4ybd7H) explicitly values the calibration ablation as a contribution in itself. On π0.5, Table 3, p. 9 reports 659 successes in 800 for first-forward thresholds. Covering all steps on one frame gains one success despite lowering clipped expert mass from 29.78% to 6.98%. Using 32 frames with a pooled percentile yields 680. Preserving per-call extremes yields 777. The 32-frame calculation on pp. 5, 18 assumes independent deployment draws per channel. Task-stratified frames and hundreds of thousands of channels preclude a simultaneous guarantee.

[gt7p](https://openreview.net/forum?id=AhG6FcJBHt&noteId=9YRpmfT1ar) asks for a pooled raw maximum. The [authors](https://openreview.net/forum?id=AhG6FcJBHt&noteId=KTJrfV3NIP) get 96.8% against 97.1% for the proposed envelope. The strongest lesson is to retain rare calls. The case for filtering isolated tokens is thin. Appendix C.2, p. 19 already explains why the short expert sequence makes those operators close. Three seeds average 97.083% for LoopQuant, 97.000% for BF16 and 93.042% for ZSQ. No original competitor gets the 32 frames. DuQuant’s online token scales make direct threshold replacement a change of quantizer. [Reviewer raises](https://openreview.net/forum?id=AhG6FcJBHt&noteId=JpRYLrEAGg).

[phKY](https://openreview.net/forum?id=AhG6FcJBHt&noteId=UJXUaXdXPv) requests a baseline that fits the **same** objective approximately. [Weighted Lloyd](https://openreview.net/forum?id=AhG6FcJBHt&noteId=3QzRgESmuA) trails exact solving by just 0.374% on the objective and 0.2 points in success with calibrated activations. The [extra model](https://openreview.net/forum?id=AhG6FcJBHt&noteId=PJxt8r2zs8) is a useful limit. SmolVLA reaches 50.25%, above ZSQ’s 22.13 but well below FP16’s 67.63. Only the [author summary](https://openreview.net/forum?id=AhG6FcJBHt&noteId=ITU1Er6Ecm) relays phKY’s subsequent satisfaction.

[kCjP](https://openreview.net/forum?id=AhG6FcJBHt&noteId=RQoBI92am3) joins both reviewers on latency. Table 9, p. 21 shows slower prefix but faster repeated calls. [Matched graph capture and dispatch](https://openreview.net/forum?id=AhG6FcJBHt&noteId=Bf22W9Mzq0) yield 162.01 ms BF16 versus 93.61 packed and 86.67 fused, preserving 1.87× overall. Fusion alone saves 6.94 ms. Single-launch savings remain unisolated. The [physical arm report](https://openreview.net/forum?id=AhG6FcJBHt&noteId=xA7dR1gB2c) is qualitative. [Positive maintained](https://openreview.net/forum?id=AhG6FcJBHt&noteId=FyW8bvCeKW). Separate the compelling coverage result from the narrower advantages of each implementation choice.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [gt7p](https://openreview.net/forum?id=AhG6FcJBHt&noteId=9YRpmfT1ar) | 70 | substantive | Specifies the simpler raw-max control and traces prefix overhead. Treats half-precision arithmetic as excluding a memory benefit too readily. |
| [phKY](https://openreview.net/forum?id=AhG6FcJBHt&noteId=UJXUaXdXPv) | 70 | substantive | Distinguishes exact optimization from fitting levels at all and notes discordance between clipping and task success. No direct follow-up is archived. |
| [kCjP](https://openreview.net/forum?id=AhG6FcJBHt&noteId=RQoBI92am3) | 60 | substantive | Specifies the common dispatch baseline and requests transfer limits. Accepts qualitative arm discussion without quantitative outcomes. |

<!-- checked pages=1-23 reviews=all discussion=all -->
