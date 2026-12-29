# QuS — Towards High-Performance EfficientViT on FPGA by Quantization and Streamline Co-Design

Coverage | Paper: pp. 1–14, all extracted text including references, through Appendix A.4. Some chart and table labels overlap in extraction | Reviews: 4/4 | Discussion: 7/7 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · B2DRmwStm9](https://openreview.net/pdf?id=B2DRmwStm9) · [Reject](https://openreview.net/forum?id=B2DRmwStm9&noteId=7t1iOAVsYm)

## Where does software actually constrain hardware?

QuS tries to make EfficientViT useful on an FPGA by adjusting scales per channel during calibration while retaining tensor-wise activation quantization at execution. The balancing exponent comes from a clipped sigmoid of channel standard deviation divided by mean. A smooth rounding rule sharpens during reconstruction. On hardware, the designer selects inputs by stride, splits kernels across packed multiplications and accumulates the key/value product before using buffered queries. [Sections 3.1–3.3, pp. 4–7](https://openreview.net/pdf?id=B2DRmwStm9#page=4). These ideas share a precision target. To establish a stronger co-design result, identify a software choice whose accuracy gain changes when the hardware constraint changes.

[Table 1, p. 7](https://openreview.net/pdf?id=B2DRmwStm9#page=7) gives W4A4QKV8, average 4.7 bits. On B1 at 224 the gain from 43.52 to 68.22 is 24.70 percentage points against OmniQuant. SmoothQuant plus QDrop reaches 65.51, narrowing that gain to 2.71 points. FP32 is 79.39. On B2 at 224 [Table 4, p. 9](https://openreview.net/pdf?id=B2DRmwStm9#page=9) gives 72.11 for fixed α = 0.75 versus 72.50 adaptive. The component ablation in Table 5 is at eight bits. These numbers answer different questions about the importance of the channel statistic.

## Checks the reviews made possible

* [iTdT](https://openreview.net/forum?id=B2DRmwStm9&noteId=pmqWmGV9mw) checks throughput denominators, finds a specific packed product in the wrong cycle, and asks what per-channel quantization and calibration would actually cost. The [first reply](https://openreview.net/forum?id=B2DRmwStm9&noteId=CkAIq2lxcq) reports a single convolution at 47.7 versus 35.4 thousand LUTs and 712.1 versus 898.4 FPS for channel-wise versus tensor-wise execution. This quantifies a real constraint but lacks the corresponding accuracy gain. The [second reply](https://openreview.net/forum?id=B2DRmwStm9&noteId=ZmOJhxqH7C) reports about four hours and B1 accuracy of 32.8, 46.2, 54.6 and 68.2 at successive 5,000-step intervals. A 13.6-point final rise gives little evidence of convergence. [Appendix A.1, p. 12](https://openreview.net/pdf?id=B2DRmwStm9#page=12) uses 1,024 reconstruction images.
* [pjAq](https://openreview.net/forum?id=B2DRmwStm9&noteId=2MjbfHMYiE) asks for broader hardware and consistent counting of lookup-table work. The [reply](https://openreview.net/forum?id=B2DRmwStm9&noteId=S2xWXjxwk2) adds a particularly informative control in [Table 6, p. 14](https://openreview.net/pdf?id=B2DRmwStm9#page=14). On KV260 at 200 MHz with the same UltraNet and 296 DSPs, throughput rises 867 to 1,043 FPS with BRAM rising 126.5 to 136.5. This supports the packing technique on a second network.
* [Lw3w](https://openreview.net/forum?id=B2DRmwStm9&noteId=6tlJukV6uT) asks what is new, why linear attention and how much survives matched clock and resource budgets. The [architecture response](https://openreview.net/forum?id=B2DRmwStm9&noteId=8mmZpKjbdC) identifies exponentiation cost and awkward convolution layouts. The [clock calculation](https://openreview.net/forum?id=B2DRmwStm9&noteId=X2R6BnELXc) extrapolates Trio-ViT from 447 to about 670 FPS at 300 MHz. Timing closure and an equally resourced full design remain untested.
* [K7fS](https://openreview.net/forum?id=B2DRmwStm9&noteId=GjeBVcEhVf) questions whether reconstruction is fine-tuning, the sigmoid range and actual coupling. The [answer](https://openreview.net/forum?id=B2DRmwStm9&noteId=CZyuYWvIhX) distinguishes calibration from supervised training, derives annealed rounding and identifies the eight-bit exception. The revised range assumes a positive mean. Equation 3 leaves zero and negative means untreated, and sigmoid(0.5) is about 0.622. Check actual channel statistics and implementation before generalizing.

## Recompute the normalization

[Table 2, p. 8](https://openreview.net/pdf?id=B2DRmwStm9#page=8) equates 32 LUTs with one DSP. Applying that convention literally gives HG-PIPE 3,947.5 / (78 + 212,700/32) ≈ 0.587 as shown, but QuS 3,069.5 / (1,911 + 198,600/32) ≈ 0.378 versus printed 0.455. Obtain the counted LUT subset. The 2,257 versus 636.9 FPS comparison also changes precision and reported accuracy from 79.9 to 70.1. Despite the [author summary](https://openreview.net/forum?id=B2DRmwStm9&noteId=ZByUT7cHhU), the [chair](https://openreview.net/forum?id=B2DRmwStm9&noteId=mESo7XgJz4) retains the comparison concerns. Give the matched hardware control priority over the larger cross-platform speedup.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer iTdT](https://openreview.net/forum?id=B2DRmwStm9&noteId=pmqWmGV9mw) | 70 | substantive | Checks the efficiency denominator and an individual scheduled multiplication, then asks for the calibration trajectory. Does not supply a corrected normalized comparison. |
| [Reviewer pjAq](https://openreview.net/forum?id=B2DRmwStm9&noteId=2MjbfHMYiE) | 60 | substantive | Identifies the missing cost of LUT-heavy designs. A newer device alone would not control resources. |
| [Reviewer Lw3w](https://openreview.net/forum?id=B2DRmwStm9&noteId=6tlJukV6uT) | 60 | mixed | Targets clock and resource confounds and asks about softmax cost. The relative model-quality premise remains untested. |
| [Reviewer K7fS](https://openreview.net/forum?id=B2DRmwStm9&noteId=GjeBVcEhVf) | 70 | substantive | Connects the sigmoid range, optimized weight offsets and the title’s co-design claim. Assumes the coefficient is always positive. |

<!-- checked pages=1-14 reviews=all discussion=all -->
