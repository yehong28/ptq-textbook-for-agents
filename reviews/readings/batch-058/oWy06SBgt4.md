# 1-Bit FQT — Pushing the Limit of Fully Quantized Training to 1-bit

Coverage | Paper: pp. 1–26, all extracted text including references, through p. 26. Several equations, plots and table entries on pp. 6, 16, 18–20 and 23–26 are corrupted in extraction. Separate code was not inspected | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2025 manuscript · oWy06SBgt4](https://openreview.net/pdf?id=oWy06SBgt4) · [Reject](https://openreview.net/forum?id=oWy06SBgt4&noteId=flv7ciejiN)

## What a single bit buys

The authors want the three dense products of training to use binary hardware. [Sections 3–5, pp. 3–7](https://openreview.net/pdf?id=oWy06SBgt4#page=3) use deterministic forward quantization and aim to preserve the corresponding gradient in expectation. They sample activation-gradient groups by range, rescale retained groups by inverse probability and split their b-bit codes into binary planes. Keeping roughly one group in b pays for those b planes. Different sample and channel groupings put scales outside each product's reduction. This counts expected code slots. The scales, masks, dequantized tensors and optimizer state have separate costs.

[Tables 1–3, p. 8](https://openreview.net/pdf?id=oWy06SBgt4#page=8) show the useful result. At the same nominal one-bit budget ResNet-18 averages 60.53 at b = 4 against 54.01 with per-sample quantization (PSQ) and 66.10 with full-gradient QAT. Flowers reaches 79.28 against 78.85 for QAT, Cars only 37.88 against 50.81. Raising the **average** precision to two and four gives 64.52 and 66.26. The last exceeds the supposed QAT upper bound, which is a reference score. [Table 9, p. 24](https://openreview.net/pdf?id=oWy06SBgt4#page=24) puts ImageNet training from scratch at 21.63 against 57.10 with XNOR-Net++ and 39.12 against 62.50 with AdaBin.

## What the votes test

- [cWvz, 5](https://openreview.net/forum?id=oWy06SBgt4&noteId=iW5Qt51BBN) credits the optimizer question, asks for modern language models, packing costs, BF16 and time to train, and records a score increase. [Table 8](https://openreview.net/pdf?id=oWy06SBgt4#page=23) does show GPT2-xl on Shakespeare but only through iteration 20, with loss 3.24 against 2.85. Appendix E.4 discusses overhead while excluding endpoint layers. Neither settles time to a quality target.
- [M3f1, 6](https://openreview.net/forum?id=oWy06SBgt4&noteId=pzAcnlD8em) sees potential in transfer on small devices, asks for peak memory, INT8, depth, optimizer sensitivity and why eight retained bits hurt. With the same expected budget doubling b halves expected retention. The quoted 5.13× is the best listed Hygon VGG16 result at 32 pixels, dropping to 2.73× at 224. Raspberry Pi 5 ResNet-18 at 64 gives 0.97× [Table 4](https://openreview.net/pdf?id=oWy06SBgt4#page=9). A theoretical 32× payload saving does not establish memory fit.
- [wULn, 8](https://openreview.net/forum?id=oWy06SBgt4&noteId=gqRI4etUI9) values even partial feasibility but identifies the closest Householder alternative, momentum SGD as a noise filter and the precision of intermediate products. [Algorithm 1](https://openreview.net/pdf?id=oWy06SBgt4#page=21) restores scales after multiplication. Measure transient storage and bandwidth before the next pruning step. [Appendix E](https://openreview.net/pdf?id=oWy06SBgt4#page=23) uses batch 64 for device timing and 128 for simulated classification accuracy.
- [VHKA, 3](https://openreview.net/forum?id=oWy06SBgt4&noteId=Ym4CCjZry0) challenges the upstream ImageNet QAT cost, hardware complexity, wider models and recent alternatives. [Table 10](https://openreview.net/pdf?id=oWy06SBgt4#page=25) supplies ResNet-50 at 66.44 versus 71.84, and Table 2 varies precision within two methods. External low-bit comparisons remain material.
- The [chair](https://openreview.net/forum?id=oWy06SBgt4&noteId=RK1sK4BjGE) credits new nonconvex analysis, ResNet-50 and Householder comparisons but retains concerns over distinction and scale. Appendix B and Table 10 appear here. The Householder reply is known through the chair only. No author note is archived.

## A cheaper falsification

Freeze a gradient group g. With retention probability p and inverse correction the mask alone contributes squared error in expectation of (1/p − 1)‖g‖² before rounding. [Appendix C.2](https://openreview.net/pdf?id=oWy06SBgt4#page=20) approximates retention by a deterministic split under extreme range separation. Test equal ranges and nearly constant nonzero groups, verify feasible probabilities and measure both error terms. Then replay matched injected noise with tuned momentum SGD and Adam. Comparing regret upper bounds cannot rank actual errors. Even the [p. 15 SGD step](https://openreview.net/pdf?id=oWy06SBgt4#page=15) replacing αₜ by a larger α inside a negative loss-gap term needs justification for positive gaps. The measured transfer gain can survive both theoretical objections.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer cWvz](https://openreview.net/forum?id=oWy06SBgt4&noteId=iW5Qt51BBN) | 60 | mixed | Asks what preprocessing the speedup counts and updates the score. Dataset characterization misses some evidence in the available version. |
| [Reviewer M3f1](https://openreview.net/forum?id=oWy06SBgt4&noteId=pzAcnlD8em) | 60 | mixed | Connects retention and apparently perverse eight-bit results to the implementation. Overstates both the speed average and likely memory benefit. |
| [Reviewer wULn](https://openreview.net/forum?id=oWy06SBgt4&noteId=gqRI4etUI9) | 70 | substantive | Follows the precision transition through the product and identifies two distinct missing controls. No independent trace or rerun. |
| [Reviewer VHKA](https://openreview.net/forum?id=oWy06SBgt4&noteId=Ym4CCjZry0) | 60 | substantive | Counts upstream training and asks how grouping scales to a device. Several requested settings appear in this manuscript version. |

<!-- checked pages=1-26 reviews=all discussion=all -->
