# PebbleVideo — On-Device Video Generation via Extreme Model Compression

Coverage | Paper: pp. 1–30 of 30 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 15 author replies and 5 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=s6DxZ6awYc#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=s6DxZ6awYc) · [Chair](https://openreview.net/forum?id=s6DxZ6awYc&noteId=QbAxvAtLPt) · [Reject](https://openreview.net/forum?id=s6DxZ6awYc&noteId=wmLDDTWC9N)

## Two kinds of difficulty can move in opposite directions

PebbleVideo aims to fit full bidirectional attention on a phone by cutting parameters. At a fixed diffusion step the authors project each block’s state through the final head and a solver step. They align the resulting depth sequences with and without a block by dynamic time warping and average the path-normalized discrepancies across teacher inputs (TAFD, pp. 4–6). A low score for **skipping** nominates that block for **narrowing** heads and channels in stages with second-order compensation and recovery (pp. 20–22). Encoder replacement or pruning, four-step distillation and mixed-precision mobile execution contribute separately.

[JdHS](https://openreview.net/forum?id=s6DxZ6awYc&noteId=U2j69Gxgwg) asks whether to judge the system or the pruning rule. Reference videos make the video-to-video task expensive while giving the model appearance and motion that text-only systems must generate (p. 15). The initial 20-fold latency comparison crosses hardware and pipelines. The [same-device rerun](https://openreview.net/forum?id=s6DxZ6awYc&noteId=o2cevniiM3) puts NeoDragon at 93.02 seconds for 4,480 tokens against PebbleVideo’s 146.80 seconds for 8,960. The [authors](https://openreview.net/forum?id=s6DxZ6awYc&noteId=MCHiip1Tz1) call the faster 64.24-second run matched, though it uses 5,120 tokens and still changes the task. The 28 FPS headline belongs to an RTX 5090 (Tables 2–3, pp. 8–9).

The [Wan text-only trial](https://openreview.net/forum?id=s6DxZ6awYc&noteId=zGg0cG8CjQ) adds official aggregate scores of 81.55 versus 80.99 and 80.67 for two alternative pruning rules. The [complete compressed model](https://openreview.net/forum?id=s6DxZ6awYc&noteId=SfrD91EsaK) scores 80.82 without mobile deployment. [JdHS holds](https://openreview.net/forum?id=s6DxZ6awYc&noteId=ryWU6bdKTE). [6,220 videos](https://openreview.net/forum?id=s6DxZ6awYc&noteId=c0FkPlRcJK) cannot quantify variation across training runs. The human study (p. 26) compares systems, leaving the criterion’s perceptual value open.

## Insist on consistent effect-size standards

[5wRX](https://openreview.net/forum?id=s6DxZ6awYc&noteId=atewtfH5ni) asks whether the skip score predicts quality after narrower blocks recover. [At twenty blocks](https://openreview.net/forum?id=s6DxZ6awYc&noteId=QJGENYP9b2), TAFD beats pointwise scoring 87.17 to 86.13 on the six-metric mean, up from the reviewer’s 0.28 margin at eight. The [rankings](https://openreview.net/forum?id=s6DxZ6awYc&noteId=vJfrW8UL1V) and [Euler endpoint argument](https://openreview.net/forum?id=s6DxZ6awYc&noteId=1oh6Vwa3El) leave the predictive correlation unmeasured. The former reply’s mobile 83.47 conflicts with Table 1’s reproducible mean 87.46. [5wRX holds but promises support](https://openreview.net/forum?id=s6DxZ6awYc&noteId=e5GQubLyzV). The ethics flag has no stated reason.

[Hewt](https://openreview.net/forum?id=s6DxZ6awYc&noteId=NsqGAa76Nx) separates training cost, transfer and step count. [960 A800 GPU-hours and FiVE-Bench](https://openreview.net/forum?id=s6DxZ6awYc&noteId=u4MJnuR24a) supplement [Table 9](https://openreview.net/forum?id=s6DxZ6awYc&noteId=7YIqwRwZib) (p. 19). Structural changes cut 60.08 seconds to 38.05, distillation to 1.75. [Hewt challenges](https://openreview.net/forum?id=s6DxZ6awYc&noteId=CHnpvS8RU4) treating a 0.26 deficit as negligible while celebrating 0.28 and 0.43 gains. The [reply](https://openreview.net/forum?id=s6DxZ6awYc&noteId=i3wrBHbhzd) invokes cross-system caveats, yet Table 11 (p. 23) explicitly reports the 0.43 gain under matched training. Predeclare tolerable loss versus the teacher and a meaningful gain versus equal-budget alternatives separately.

[Hewt requests manuscript changes](https://openreview.net/forum?id=s6DxZ6awYc&noteId=JeMSCfTVtF) and [offers a raise](https://openreview.net/forum?id=s6DxZ6awYc&noteId=lCPHGsgl6i) after the [revision](https://openreview.net/forum?id=s6DxZ6awYc&noteId=zC8AIT2ocT), absent from this extraction. The [chair](https://openreview.net/forum?id=s6DxZ6awYc&noteId=QbAxvAtLPt) rejects over novelty, unmatched speed, attribution and uncertainty despite [reported support](https://openreview.net/forum?id=s6DxZ6awYc&noteId=31ZcPnP4bJ). Page 10 denies AI-assisted work.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [JdHS](https://openreview.net/forum?id=s6DxZ6awYc&noteId=U2j69Gxgwg) | 80 | substantive | Reassesses the new backbone and distinguishes computational demand from how visual conditioning eases synthesis. The original phone comparison crossed hardware. |
| [Hewt](https://openreview.net/forum?id=s6DxZ6awYc&noteId=NsqGAa76Nx) | 80 | substantive | Checks the reply against two earlier margins and verifies the revised manuscript. Similar numerical margins can still have different decision thresholds. |
| [5wRX](https://openreview.net/forum?id=s6DxZ6awYc&noteId=atewtfH5ni) | 70 | substantive | Separates skip ranking from damage after narrowing and prompts the full-scale comparison. Supports acceptance without the requested correlation. |

<!-- checked pages=1-30 reviews=all discussion=all -->
