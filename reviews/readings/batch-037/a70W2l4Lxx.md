# Latent Diffusion Model Watermarks can be Removed by VAR Regeneration

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 8 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=a70W2l4Lxx#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=a70W2l4Lxx) · [Chair](https://openreview.net/forum?id=a70W2l4Lxx&noteId=bbtPWVO7yI) · [Reject](https://openreview.net/forum?id=a70W2l4Lxx&noteId=EM5BdLyQ6U)

## An average can reverse without changing any observation

The authors study whether image provenance survives regeneration. They seek to explain variation across reconstruction models and claim a favorable trade-off between their aggregate detection outcome and visual fidelity. Tables 1–2 (p. 7) encompass eight latent-domain systems plus five others. The latent subset matters because it is the population named in the title. The manuscript reports 5,000 inputs per dataset per method across two datasets (p. 6).

[n1Gj](https://openreview.net/forum?id=a70W2l4Lxx&noteId=d1feHHpGKZ) recomputes the means. The original 92.8% versus 90.0% comparison joins an eight-method mean to a thirteen-method mean. Averaging the eight rows equally gives 92.85% versus 95.69%. The [reply](https://openreview.net/forum?id=a70W2l4Lxx&noteId=VDPrebcAdy) instead reports the all-thirteen comparison, 94.67% versus 90.0%, and clarifies that the denominator pools initially detected images across both datasets. That is a defensible broader estimand. It does not answer the subset question. The same reviewer observes that FID compares image distributions. The alternative CtrlRegen has higher paired PSNR and SSIM, 21.67 and 0.671 versus 19.45 and 0.527. A realistic image can differ materially from its particular source.

## How far the theory travels

[41wU](https://openreview.net/forum?id=a70W2l4Lxx&noteId=gPu6tSwlfT) asks whether the sufficient preservation condition in Eq. 4 (p. 4) ever holds empirically, requests a baseline for reconstruction alone, and distinguishes a decision at one threshold from separability across thresholds. The [authors](https://openreview.net/forum?id=a70W2l4Lxx&noteId=uNYN4IanYQ) add controls and calibration information, acknowledge difficulty testing tightness and narrow the family of generators covered. Their [second reply](https://openreview.net/forum?id=a70W2l4Lxx&noteId=h3NbhMEOti) supplies separability scores on six systems and defends novelty through evaluation and theory. It also questions the realism of modifying one part of a dependent representation in isolation, which weakens the interpretation of the original Table 5 ablation.

[CzHn](https://openreview.net/forum?id=a70W2l4Lxx&noteId=ptVlCbcGv0) sees value in connecting the argument to a simple model but asks about the key distributional assumption, simpler alternatives, prior work and scope. The [authors](https://openreview.net/forum?id=a70W2l4Lxx&noteId=Em4Zde6lgG) report an additional ablation with visibly different fidelity metrics and expand related work. Observing a response in a chosen detector cannot establish a small distance between whole distributions as assumed in Appendix C (p. 20).

[T7V7](https://openreview.net/forum?id=a70W2l4Lxx&noteId=kJgQ7qEWbV) independently identifies this gap and asks whether raw fractions have comparable meaning across representations. The [reply](https://openreview.net/forum?id=a70W2l4Lxx&noteId=tLGD9XN2S7) extends the narrow comparison to another system and defers comprehensive trade-off curves. A [clarification](https://openreview.net/forum?id=a70W2l4Lxx&noteId=BbwkeEb8UD) explains the puzzling FID ordering in Tables 2 and 4. The latter uses only 1,000 MS COCO images. Comparing those rows as a single curve would mix sample sizes and populations.

## What the decision preserves

The [revision summary](https://openreview.net/forum?id=a70W2l4Lxx&noteId=NafqpmxNeD) lists changes beyond the archived PDF. Despite [chair](https://openreview.net/forum?id=a70W2l4Lxx&noteId=kmKjAHUGU5) and [author](https://openreview.net/forum?id=a70W2l4Lxx&noteId=sPtlPDTBOa) requests, the [chair report](https://openreview.net/forum?id=a70W2l4Lxx&noteId=bbtPWVO7yI) records no score changes and recommends rejection. A transferable reporting rule follows. State the target population first, keep a common denominator, and distinguish resemblance to a distribution from fidelity to an individual.

Page 10 discloses AI use in proof writing, code, information retrieval and prose polishing, and explicitly excludes translation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [41wU](https://openreview.net/forum?id=a70W2l4Lxx&noteId=gPu6tSwlfT) | 70 | substantive | Checks the proof against the empirical margin and distinguishes detection at a threshold from separability. Some proposed coverage goes beyond the named generator family. |
| [n1Gj](https://openreview.net/forum?id=a70W2l4Lxx&noteId=d1feHHpGKZ) | 70 | substantive | Independently recomputes both subset means and identifies the opposing paired metrics. Their comparison still lacks matched fidelity. |
| [CzHn](https://openreview.net/forum?id=a70W2l4Lxx&noteId=ptVlCbcGv0) | 60 | substantive | Questions the key assumption and distinguishes computational value from a leading average. The initial endorsement of the explanation goes beyond the evidence. |
| [T7V7](https://openreview.net/forum?id=a70W2l4Lxx&noteId=kJgQ7qEWbV) | 70 | substantive | Traces a theorem to its untested premise and spots a hidden dataset mismatch. FID need not be monotonic in paired distortion even on a fixed dataset. |

<!-- checked pages=1-23 reviews=all discussion=all -->
