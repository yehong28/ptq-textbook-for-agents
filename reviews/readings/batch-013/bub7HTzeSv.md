# Rethinking Shrinkage Bias in LLM FP4 Pretraining — Geometric Origin, Systemic Impact, and UFP4 Recipe

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 3 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=bub7HTzeSv#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=bub7HTzeSv) · [Chair](https://openreview.net/forum?id=bub7HTzeSv&noteId=xGOVf8PTJ0) · [Reject](https://openreview.net/forum?id=bub7HTzeSv&noteId=2TvtvM9Ddg)

## A crossover is stronger evidence for a recipe than for its explanation

The authors ask whether spreading outliers with a random Hadamard transform changes the best four-bit grid. On the input to the second MLP projection, E2M1 beats uniform E1M2 before rotation, 21.90 versus 19.94 dB signal-to-quantization-noise ratio. After rotation E1M2 leads, 23.19 versus 20.00. The input to the first projection barely changes (p. 7, Fig. 4). Some E2M1 forward outputs even improve (Fig. 8, p. 14). That variation is a useful prediction about where uniform spacing earns its cost.

UFP4 combines E1M2 with rotation on forward, activation-gradient and weight-gradient matrix products. The E2M1 reference rotates only the last. Both use 16-element blocks, FP32 scales and stochastic rounding on the upstream gradient dY (Table 1, p. 6). Across the final thousand steps of the 124B MoE run, the absolute relative loss gap to BF16 falls from 1.7308% to 1.3863% (pp. 7–8). This compares two jointly chosen recipes. The dense ablations in Table 2 establish a rotation and rounding benefit within E1M2. Appendix C describes a separate E2M1 search.

## Where the causal claim breaks

[kTXr](https://openreview.net/forum?id=bub7HTzeSv&noteId=IkMcye0KR7) offers a simpler explanation. An effectively integer grid may just yield lower distortion on roughly Gaussian rotated inputs. The authors’ [reply](https://openreview.net/forum?id=bub7HTzeSv&noteId=0FRChE67OJ) distinguishes geometric and distributional bias but overstates what survives stochastic rounding. In Eq. 2 (p. 4), a locally uniform magnitude inside the E2M1 cell for 2 has a mean nearest-rounding error of −0.125. Across a globally uniform density on the full representable range, the two halves of every interval between adjacent levels cancel exactly, even with unequal spacings. Further, the stochastic rule on p. 3 preserves each in-range value in expectation on either grid. Its variance still depends on spacing. Only dY gets that protection here.

[ixzf](https://openreview.net/forum?id=bub7HTzeSv&noteId=7LP0MRhmVw) asks for the missing chain of observations. Which bins receive more mass, what signed error do they produce, and does the aligned signal actually decay over depth? A reduction in squared error cannot answer those questions. Appendix E (p. 16) needs residuals after multiplication to have negligible projection onto the output. Orthogonality of each operand’s residual to that operand alone does not imply this. The reviewer also asks about tensor provenance, each backward path, adaptive scaling, other formats, uncertainty and downstream utility. No direct reply appears.

[DjrA](https://openreview.net/forum?id=bub7HTzeSv&noteId=nmSpEWIgWr) points to prior attenuation correction, rotation on both backward products, established kernel fusion and missing external recipes. The [reply](https://openreview.net/forum?id=bub7HTzeSv&noteId=gyN9w6eKfF) cites forward noise as a reason for limiting stochastic rounding. Its separate comparison reduces E2M1’s relative gap from 1.8706% to 1.0686% with Four Over Six and MS-EDEN. E1M2 goes from 1.0199% to 0.7448% with MS-EDEN. Rotation scopes still differ and the reply omits run scale. The [continuation](https://openreview.net/forum?id=bub7HTzeSv&noteId=8G15sXB8wC) concedes the components are known. Figure 10 (p. 15) times quantization kernels only.

## What survives

The [chair](https://openreview.net/forum?id=bub7HTzeSv&noteId=xGOVf8PTJ0) cites prior art and unresolved attribution in the [rejection](https://openreview.net/forum?id=bub7HTzeSv&noteId=2TvtvM9Ddg). A decisive test would match rotation and rounding, measure per-bin mass, projected attenuation and orthogonal error, then correct just the projection. If training still separates at matched attenuation, the grid comparison remains valuable while variance and local resolution deserve a larger role in the explanation.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [DjrA](https://openreview.net/forum?id=bub7HTzeSv&noteId=nmSpEWIgWr) | 60 | substantive | Locates earlier attenuation correction and distinguishes the two backward products. No independent implementation check. |
| [kTXr](https://openreview.net/forum?id=bub7HTzeSv&noteId=IkMcye0KR7) | 70 | substantive | Suggests a near-integer grid on roughly Gaussian inputs as a simpler explanation for the improvement. |
| [ixzf](https://openreview.net/forum?id=bub7HTzeSv&noteId=7LP0MRhmVw) | 70 | substantive | Requests the chain from changed bin occupancy through signed error to restored alignment. Each link could fail separately. |

<!-- checked pages=1-17 reviews=all discussion=all -->
