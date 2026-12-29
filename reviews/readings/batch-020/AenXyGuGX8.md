# DyQ-VLA — Dynamic Quantization and Compensation for VLA models with Runtime Error Awareness

Coverage | Paper: pp. 1–25 of 25 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 0 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=AenXyGuGX8#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=AenXyGuGX8) · [Chair](https://openreview.net/forum?id=AenXyGuGX8&noteId=ohptIikg3C) · [Accept](https://openreview.net/forum?id=AenXyGuGX8&noteId=4u1teLblZc)

## How can the faster query lose the race?

DyQ-VLA targets total inference time across a manipulation episode. Table 2, p. 8 gives a useful reversal. ActQuant on π0.5 LIBERO runs 1.10× faster per query relative to BF16 but only 0.92× as fast over a rollout. DyQ-VLA reports 1.81× and 1.93×. The 19.8% reduction in successful-episode steps uses QuantVLA W4A8 as comparator, falling to 6.4% against BF16. Only the separate tabletop test measures physical completion speed (1.59×, p. 25). Authors disclose AI language editing on p. 10.

Sections 3–4, pp. 3–6 distinguish dispersed translation from accumulating rotation deviation. Algorithm 1 on p. 20 keeps weights at W4, picks the fastest activation configuration passing estimated error thresholds and distributes a bounded correction from signed projected rounding residuals over the executed actions. Appendix C.3, pp. 17–18 asks whether the proxy tracks **decreases**. Unsigned sums may correlate with level simply by increasing over time. Their change cannot beat predicting zero on a decreasing segment. The signed proxy beats this baseline in median normalized error across suites. This supports tracking, leaving corrective causality open.

[NBTd](https://openreview.net/forum?id=AenXyGuGX8&noteId=MK2Kj4qqQz) asks whether departing from one demonstration is undesirable when many successful paths exist. Appendix B.2, p. 14 qualifies the criticism. The perturbation study uses a matched unperturbed execution at the same precision. Task error uses aligned demonstrations. Changing the latter can alter reported quality without directly altering online inputs. Restricting errors and steps to each method’s successes can change which cases are averaged. Compare shared successes alongside all-episode completion curves. A filename fragment appears in the review without an explanation of provenance.

[GKLa](https://openreview.net/forum?id=AenXyGuGX8&noteId=xTDozlZKLD) uses Table 5 on p. 9 to infer that dynamics speed up more than step count explains. Without compensation, the implied per-step speed ratio is about 1.19 from (1.89/1.44) × (155.1/171.5). This motivates static A2 and matched kernels. It cannot establish majority A2 use. Particularly useful is a proposed fake residual computed alongside BF16. Rotation drift already appears before quantization. A benefit there would suggest that residuals inform a general action correction. Only π0.5 was physically tested, correcting the review’s broader description.

[mnnE](https://openreview.net/forum?id=AenXyGuGX8&noteId=MhtDCzB4or) requests selection traces, fallback frequency, a feedback-specific control and more physical trials. Table 3 and p. 25 give 44 versus 45 successes in 60 trials. The [chair](https://openreview.net/forum?id=AenXyGuGX8&noteId=ohptIikg3C) reports unanimous support and additional trials, traces, shared-backend tests and ablations. [GKLa acknowledges a reply](https://openreview.net/forum?id=AenXyGuGX8&noteId=lkFYfAIGtS). No reply text or such revised tables appear in this archive. Treat the questions as experimentally precise leads and the resolution as reported secondhand.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [GKLa](https://openreview.net/forum?id=AenXyGuGX8&noteId=xTDozlZKLD) | 70 | substantive | Infers a speed component beyond step counts and proposes a BF16 shadow residual. Inferring the A2 frequency from aggregate speed goes too far. |
| [NBTd](https://openreview.net/forum?id=AenXyGuGX8&noteId=MK2Kj4qqQz) | 60 | substantive | Separates task utility from imitation and identifies selection among successes. The demonstration objection applies less directly to the paired sensitivity analysis. |
| [mnnE](https://openreview.net/forum?id=AenXyGuGX8&noteId=MhtDCzB4or) | 60 | substantive | Names the unreported fallback path and contrasts feedback with switching alone. Does not specify an equally costly alternative controller. |

<!-- checked pages=1-25 reviews=all discussion=all -->
