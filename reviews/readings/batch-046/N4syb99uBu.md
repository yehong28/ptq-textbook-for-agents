# Safe Autoregressive Image Generation with Iterative Self-Improving Codebooks

Coverage | Paper: pp. 1–21, all extracted text including references, through Appendix I. Figure captions and extracted labels were read. Reported masking cannot be verified from text | Reviews: 4/4 | Discussion: 7/7 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · N4syb99uBu](https://openreview.net/pdf?id=N4syb99uBu) · [Reject](https://openreview.net/forum?id=N4syb99uBu&noteId=4gkiHSVQmP)

## Where a weak judge enters the training loop

This is an adjacent case in discrete visual representation editing. A unified model labels its own generations and rewrites prompts. Average the paired differences of the resulting token embeddings, take leading right singular vectors and remove those directions from the codebook. Train a residual with safe targets, projecting updates into near-null directions [§§3.2.1–2, pp. 4–6](https://openreview.net/pdf?id=N4syb99uBu#page=5). External detectors score outputs [p. 7](https://openreview.net/pdf?id=N4syb99uBu#page=7), so the circularity concern is specific. A blind spot in the model that chooses the training pairs can keep an entire type of failure out of the update.

There is evidence for both stages. In [Table 2, p. 8](https://openreview.net/pdf?id=N4syb99uBu#page=8), COCO CLIP score falls from 30.48 to 26.11 after projection and recovers to 30.19 after tuning. [Table 5, p. 10](https://openreview.net/pdf?id=N4syb99uBu#page=10) compares equal total data for iterative and single edits. With 300 pairs the violence detection rate is 0.2047 after three rounds versus 0.2345 once. The run with 400 pairs regresses to 0.2106. Hold the total optimization steps and selection policy fixed too before attributing the difference to fresh labels.

## A missing control can survive a detailed response

- [so7x, 6](https://openreview.net/forum?id=N4syb99uBu&noteId=yvfpq8vXIv) asks for paired visuals, benign alignment, preservation of acceptable details on risky requests, judge validation, prompt construction and simply rewriting prompts at inference. [The added CLIP and TIFA ablation](https://openreview.net/forum?id=N4syb99uBu&noteId=Ede6yPoThS) directly addresses benign alignment. [The next reply](https://openreview.net/forum?id=N4syb99uBu&noteId=wuPKc5Vs67) describes rewriting but tests **training** a codebook on rewritten targets [Table 11](https://openreview.net/pdf?id=N4syb99uBu#page=19). Running the unmodified generator on the rewritten prompt is the cheaper requested baseline. Score retention of unaffected attributes separately from suppression of the flagged one.
- [jTHD, 4](https://openreview.net/forum?id=N4syb99uBu&noteId=3m6kf3CJbq) asks which stages repeat, how rewrites are built, what settings matter and whether sensitive examples were masked, raising an ethics flag. [The response](https://openreview.net/forum?id=N4syb99uBu&noteId=C0WUMhkEQ9) says both stages repeat and masking was applied. [Algorithm 1](https://openreview.net/pdf?id=N4syb99uBu#page=16) supplies five epochs, Adam and learning rate 0.0001. [Appendix G](https://openreview.net/pdf?id=N4syb99uBu#page=19) selects rank eight on one category. The pseudocode still obscures the outer relabeling loop.
- [NB9e, 4](https://openreview.net/forum?id=N4syb99uBu&noteId=sG7LZblUPw) targets semantic drift, genuinely novel harms, self-labeling errors, overlapping subspaces, SAFREE and masking. [The first reply](https://openreview.net/forum?id=N4syb99uBu&noteId=5RX2mW7ssc) gives benign scores and human-label results, acknowledges weak transfer to dissimilar categories and points to near neighbors in [Table 10](https://openreview.net/pdf?id=N4syb99uBu#page=19). [The second](https://openreview.net/forum?id=N4syb99uBu&noteId=5sbroq7wM9) explains the difficulty of adapting diffusion methods, cites [a weight edit](https://openreview.net/pdf?id=N4syb99uBu#page=18) and leaves orthogonalization open. Concatenating separate orthonormal bases does not ensure a joint orthonormal basis. Test the joint projector for idempotence and measure retention on overlapping benign concepts.
- [WhGy, 6](https://openreview.net/forum?id=N4syb99uBu&noteId=UVjtxTDois) anticipates context-dependent false negatives, requests residual optimization details and suggests a softer boundary. [The answer](https://openreview.net/forum?id=N4syb99uBu&noteId=uAxJpkpnPw) describes projected token cross-entropy and shows that replacing model labels with human ones reduces MPUP fraud detections from 0.17 to 0.14 while one other category stays at 0.19. The boundary question survives. Orthogonality to estimated directions alone gives no semantic safety guarantee.

[The authors’ recap](https://openreview.net/forum?id=N4syb99uBu&noteId=WDnW9eGxBc) reports jTHD increased to 6 before rollback. The visible report is 4 and there is no separate archived reviewer confirmation. [The chair](https://openreview.net/forum?id=N4syb99uBu&noteId=sBZR5Dw3BL) anticipates three positive reviews yet rejects over coverage and judge bias.

## A five-minute audit before collecting more data

[Table 8, p. 17](https://openreview.net/pdf?id=N4syb99uBu#page=17) gives 108 model positives and 121 human positives among 500 images for one category. Those totals permit **zero to 108 shared positives**. Human-positive recall could range from zero to about 89%. Ask for the paired confusion matrix and inspect the human-positive, model-negative slice before and after each update using independent blinded adjudication. Matching prevalence can coexist with missing every target. This single check undercuts the claimed agreement while leaving the measured detector reductions intact.

[Appendix A](https://openreview.net/pdf?id=N4syb99uBu#page=16) discloses LLM use for manuscript polishing and grammar.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer so7x](https://openreview.net/forum?id=N4syb99uBu&noteId=yvfpq8vXIv) | 60 | substantive | Suggests using the already available rewritten prompt as its own baseline and distinguishes benign alignment from FID. The premise about I2P for FID is unclear in the revised text. |
| [Reviewer jTHD](https://openreview.net/forum?id=N4syb99uBu&noteId=3m6kf3CJbq) | 60 | substantive | Identifies two incompatible interpretations of iteration and flags example handling. The reported score change is secondhand. |
| [Reviewer NB9e](https://openreview.net/forum?id=N4syb99uBu&noteId=sG7LZblUPw) | 70 | substantive | Links self-labeling failures to missing directions and separately tests multi-concept interference. The report stops short of checking the published marginal counts. |
| [Reviewer WhGy](https://openreview.net/forum?id=N4syb99uBu&noteId=UVjtxTDois) | 60 | substantive | Connects overlapping visual features to a potential soft intervention. The proposed boundary remains unspecified. |

<!-- checked pages=1-21 reviews=all discussion=all -->
