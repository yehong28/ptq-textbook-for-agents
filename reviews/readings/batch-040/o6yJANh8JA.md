# PaletteDiff — Native-Resolution Pixel-Art Sprite Generation with Palette-Projected Diffusion

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=o6yJANh8JA#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=o6yJANh8JA) · [Chair](https://openreview.net/forum?id=o6yJANh8JA&noteId=aZf0UNpshV) · [Reject](https://openreview.net/forum?id=o6yJANh8JA&noteId=bR9YFqJNbS)

## Reversing a ranking by choosing the real images

The archive indexes this work as *Pixel Art Is a Palette, Not a Downscale*. The PDF calls it PaletteDiff. Only 7.1% of the original sprites are natively at most 16 pixels. Downscaling larger artwork into that bucket gives a median 49 colours versus six for native examples (pp. 2–4). The authors remove exact duplicates, cap shrinkage at 1.5× and add 14,999 sprites. Late in diffusion, each predicted clean sprite supplies its own palette for projection of opaque pixels. Re-noising brings external images into the same sampler (p. 5).

Appendix G, Table 9 (p. 16) is the discovery. An internalized guidance model scores 10.4 Fréchet distance against the mixed reference and 170.3 against native sprites. The four-colour PaletteDiff model scores 111.2 and 31.8 respectively. Lower wins. A plausible test set would select the opposite model. On rebuilt targets with identical guidance weight 1.5, the native score moves from 87.2 to 41.6 with final quantization and to 34.1 with in-sampler projection (Table 2, p. 7). Most improvement survives the simpler intervention. The residual benefit leaves the proposed repair of visible seams a plausible explanation.

## A well-chosen reference can still reward the wrong thing

[w2Cn](https://openreview.net/forum?id=o6yJANh8JA&noteId=4KLQrHvtc5) credits that control but asks what goes beyond projected diffusion and requests specialized academic competitors and human ratings. Palette size, start time and guidance were selected on evaluation FD. Only palette size gets a split check. Appendix C confirms the native reference can overlap training. Removing near-duplicate prompts from a training-excluded native subset leaves 124 cases and preserves the ranking, 61.1 versus 76.2 without projection. This does not establish a large independent reference. The reviewer also notices ambiguity in unique-image counts and resolution definitions.

[c6ec](https://openreview.net/forum?id=o6yJANh8JA&noteId=NZohXrYXSM) challenges the relevance of pretrained features on tiny enlarged canvases, 200-caption external comparisons, community adapters and aggressive reduction of high-resolution outputs. The suggested broader test is limited-palette icons. Table 1 compares completed workflows. Those results may guide a user choosing among those workflows, with little indication of each generator’s best attainable output.

[Bmpg](https://openreview.net/forum?id=o6yJANh8JA&noteId=4AeQdPykNd) finds a consequential asymmetry. The authors choose baseline conversion on the mixed reference without palette processing. Even there, PixelOE beats the chosen box filter at 20 and 24 pixels (Appendix E, p. 16). The reviewer asks for comparable tuning, a matched-data baseline, native specialists, pack-disjoint prompts and references, and uncertainty resampled by sheet. Equal sample counts need not yield equal FD bias. Transformer transfer remains in pixel space.

The reviewer also catches an internal reversal. Inception favours six over four colours, 23.28 versus 23.79 (p. 17), and caption retrieval favours six, 22.0% versus 19.2%. Test legibility and prompt match separately on an actual game background. The [chair](https://openreview.net/forum?id=o6yJANh8JA&noteId=aZf0UNpshV) reports unanimous negative recommendations and no rebuttal. Page 10 discloses model-assisted captioning, labels, judging, experiment implementation and execution, literature checks and drafting.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [w2Cn](https://openreview.net/forum?id=o6yJANh8JA&noteId=4KLQrHvtc5) | 60 | substantive | Separates palette-only validation from full tuning and identifies inconsistencies across sections. The archived summary repeats verbatim twice, a duplication that does not establish AI use or identify its cause. |
| [c6ec](https://openreview.net/forum?id=o6yJANh8JA&noteId=NZohXrYXSM) | 60 | mixed | Distinguishes the effects of resizing from generator capability and asks about other constrained media. Discounting practitioner baselines by publication status alone is less persuasive. |
| [Bmpg](https://openreview.net/forum?id=o6yJANh8JA&noteId=4AeQdPykNd) | 70 | substantive | Checks the baseline selection criterion against the appendix, identifies the independent ranking change and proposes sheet-level uncertainty. No follow-up establishes how these tests would change the recommendation. |

<!-- checked pages=1-18 reviews=all discussion=all -->
