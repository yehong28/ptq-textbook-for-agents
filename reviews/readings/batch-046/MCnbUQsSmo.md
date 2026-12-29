# CLQ — Cross-Layer Guided Orthogonal-based Quantization for Diffusion Transformers

Coverage | Paper: pp. 1–11, all extracted text including references. The separate supplement cited on pp. 5–9 for pseudocode, ablation prompts and extra results is absent from the extraction. Figures assessed via text and captions | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · MCnbUQsSmo](https://openreview.net/pdf?id=MCnbUQsSmo) · [Reject](https://openreview.net/forum?id=MCnbUQsSmo&noteId=lvo1atwCtM)

## Which error should a later block correct?

CLQ targets low-bit image and video diffusion transformers. [Sections 3.2–3.3, pp. 4–5](https://openreview.net/pdf?id=MCnbUQsSmo#page=4) collect activations after quantizing the previous blocks, divide channels by observed peaks and apply two block Hadamard transforms. The inverse folds into weights. [Section 3.4, p. 6](https://openreview.net/pdf?id=MCnbUQsSmo#page=6) perturbs a layer and selects the largest downstream L1 shift within three blocks. It then minimizes squared Frobenius error at that location over pairs of weight clipping percentiles. Selection and fitting use different norms. [Page 7](https://openreview.net/pdf?id=MCnbUQsSmo#page=7) describes per-channel quantization with a percentile shared across each matrix.

[Table 3, p. 8](https://openreview.net/pdf?id=MCnbUQsSmo#page=8) reports W4A4 GenEval 0.509 versus dense 0.550 and ViDiT-Q 0.085. Table 4’s Open-Sora result shows overall consistency near dense, 26.33 versus 26.91, but scene consistency is 31.69 versus 45.20. Several failing alternatives have dynamic degree 100, which the authors attribute to noise. An attractive single aggregate could conceal a very different failure. The ablation increases subset scores from 0.451 to 0.549 to 0.570 to 0.591, without a clear bit setting or definition of the initial baseline.

## Which criticisms survive a reread?

- [szxA, 2](https://openreview.net/forum?id=MCnbUQsSmo&noteId=mzrGpIKOhP) distinguishes two reconstruction targets. Given a quantized prefix, matching the dense block on the perturbed input preserves the local function. Matching the original dense trajectory allows correction of previous mistakes. Compare both on identical inputs. The reviewer also questions novelty relative to static and learned rotations, and correctly distinguishes per-layer grid searches from simultaneous end-to-end training. The exponential independent-grid concern is softened by shared percentiles. PixArt image results are present despite the review’s claim about video-only testing. Reconcile the alleged ViDiT-Q discrepancy with matched configurations.
- [nt1d, 2](https://openreview.net/forum?id=MCnbUQsSmo&noteId=gGNcPWMMg2) proposes the opposite ordering. Spread peaks across groups instead of clustering them. Include random and unchanged order at several block sizes. The manuscript describes all previous blocks, despite the reviewer’s reading of a single predecessor. The stronger question concerns selection bias toward large outputs. Multiply a candidate tensor by a constant and cancel that scaling downstream. A changed winner with identical dense behavior exposes dependence on units. Compare raw and relative scores against block-output calibration at equal cost.
- [tS79, 2](https://openreview.net/forum?id=MCnbUQsSmo&noteId=WULaiFov79) asks for memory, latency and a DuQuant comparison. The concern about inference-time calibration appears misplaced. The online transform and dynamic activation quantizer deserve timing. Q-DiT is explicitly tabulated, though SVDQuant and PTQ4DiT are absent. The [abstract, p. 2](https://openreview.net/pdf?id=MCnbUQsSmo#page=2) claims 3.98× memory saving and 3.95× acceleration without the measurement setup in these pages.
- [CWXF, 4](https://openreview.net/forum?id=MCnbUQsSmo&noteId=Ge31F0k8f9) links familiar sequential calibration to the cost of revisiting timesteps, requests the actual W4A4 ablation, modern models, DVD-Quant, SVDQuant and rotation latency. Asymmetry and granularity appear in the method and settings. Whether each search replays complete trajectories is unclear. Report denoiser calls, cached activation bytes, grid points, elapsed calibration and deployed latency separately.

The [chair](https://openreview.net/forum?id=MCnbUQsSmo&noteId=xRG3OT5B1M) records no rebuttal and retains novelty, reproducibility, cost and baseline concerns. Prefer the cheap target-swap and scale-invariance tests before funding larger runs. [Page 10](https://openreview.net/pdf?id=MCnbUQsSmo#page=10) discloses LLM writing assistance for the manuscript.

## Recovered supplement

I read the text and captions of all eight pages of the [separately indexed supplement](https://openreview.net/attachment?id=MCnbUQsSmo&name=supplementary_material#page=1). These pages are outside the 11-page ledger. Figure pixels could not be inspected. Algorithm 1 specifies the top half of channels, a three-block observation window and a subsequent squared-error search. It does not explicitly show when each fitted prefix becomes active. The [additional VBench results](https://openreview.net/attachment?id=MCnbUQsSmo&name=supplementary_material#page=3) sharpen the gap between apparent video stability and semantic correctness. At W4A4, ViDiT-Q scores 94.72 on temporal flickering but zero on multiple objects and human action. CLQ scores 98.56, 41.46 and 79.00 respectively. The available text still lacks an explicit prompt list, measured kernel timings and the end-to-end run specification.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer szxA](https://openreview.net/forum?id=MCnbUQsSmo&noteId=mzrGpIKOhP) | 70 | substantive | Identifies a concrete competing target and corrects a mismatch between grid-search and end-to-end training costs. Misses the image evaluation. |
| [Reviewer nt1d](https://openreview.net/forum?id=MCnbUQsSmo&noteId=gGNcPWMMg2) | 70 | substantive | Proposes inverse and random permutations and identifies magnitude bias in the target selection. Misreads the quantized prefix. |
| [Reviewer tS79](https://openreview.net/forum?id=MCnbUQsSmo&noteId=WULaiFov79) | 50 | mixed | Seeks evidence for specific speed and memory claims. Treats calibration as online and overlooks the Q-DiT listing. |
| [Reviewer CWXF](https://openreview.net/forum?id=MCnbUQsSmo&noteId=Ge31F0k8f9) | 60 | substantive | Links diffusion timesteps to two calibration costs and asks for the ablation precision. Complete trajectory replay remains a conjecture. |

<!-- checked pages=1-11 reviews=all discussion=all -->
