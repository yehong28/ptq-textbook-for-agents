# OrBIT — Structure-Guided Embedding Compression

Coverage | Paper: pp. 1–27 of 27 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=lmBI0rWxso#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=lmBI0rWxso) · [Chair](https://openreview.net/forum?id=lmBI0rWxso&noteId=h82n88QBEy) · [Reject](https://openreview.net/forum?id=lmBI0rWxso&noteId=0vtEHZsszT)

## Three ways a learned dictionary can matter

A dictionary can change the set of representable vectors, change how quickly an optimizer finds a good vector, or change what must be stored. These are different claims. OrBIT uses selected embeddings to construct a dictionary through repeated applications of a learned shift. An encoder uses that dictionary to approximate shared codewords in overlapping views of PCA coordinates. A decoder adds indexed codewords and recombines the views. In Table 8 (p. 19) discarding the dictionary after construction leaves the reconstruction unchanged.

What remains of the first claim? Every dictionary atom lies in the span of the selected anchors because its interpolation map outputs combinations of those anchors. Every anchor also occurs in the dictionary by exact interpolation (pp. 3, 11–13). Consequently the spans coincide. Changing the shift at fixed anchors **cannot change the projection error** measured in Table 5. Beating every random subspace at 75% rank supports data-informed anchor selection. It gives no evidence for the additional shift learning.

## The strongest objection came with a favorable score

[r6xS](https://openreview.net/forum?id=lmBI0rWxso&noteId=gLeGuSBNit) counts 75 anchors in a 32-dimensional GPT-2 chart and asks what coding geometry means. Excess anchors alone cannot guarantee full rank, but Table 9 (p. 20) confirms it for the main settings. The solver even permits as many active directions as dimensions. A possible advantage lives in approximation at early stopping, numerical conditioning or training cost. None follows from coverage of the space.

[DPG3](https://openreview.net/forum?id=lmBI0rWxso&noteId=7AKMUBiGxI) asks for plain anchor and direct-optimization controls plus a separate scheduling ablation. Equation 8 changes the order of fitting. Every chart still receives seven stages. The [chair](https://openreview.net/forum?id=lmBI0rWxso&noteId=h82n88QBEy) reports nearly identical performance with anchors alone and a substantially faster direct approach with marginally higher distortion. No author reply appears in either local note archive for this forum. Treat that comparison as a chair’s account. Its settings and effect sizes cannot be independently checked here. The rejection also questions how much the projection and least-squares identities add to established theory.

[a1xJ](https://openreview.net/forum?id=lmBI0rWxso&noteId=GO3uUBmhPn) asks for modern competitors and whole-model savings. Even perfect compression of one 32,000 by 4,096 table could save only about 1.9% of seven billion equal-precision parameters. The paper compresses 10,000 sampled rows per model. At that size the 7B PCA map alone costs 2,529.69 of 2,739.97 bits per row (pp. 14–15). This fraction changes with vocabulary size. [PVFd](https://openreview.net/forum?id=lmBI0rWxso&noteId=Q5iZt5m0Bg) points to weak cosine fidelity, missing language tests, mixed product-quantizer comparisons and a presentation that obscures the algorithm. Mistral-Instruct’s PQ-q8 has both lower rate and lower distortion than OrBIT in Table 1. Page 10 discloses author use of generative AI for editing and presentation.

## How to read a cancellation percentage

At fixed rate in Table 7, tripling GPT-2 coverage removes 99.43% of local squared error during recombination. Local error itself rises from 0.18893 to 4.32155. Final original-space relative error is 0.73763 both ways. The useful result is the accounting identity that explains this apparent paradox. Always report the numerator, denominator and final error when a design changes the amount of error available to cancel.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [r6xS](https://openreview.net/forum?id=lmBI0rWxso&noteId=gLeGuSBNit) | 70 | substantive | Counts anchors and connects the acceptance test to the decoder family. Rank requires confirmation beyond counting. |
| [DPG3](https://openreview.net/forum?id=lmBI0rWxso&noteId=7AKMUBiGxI) | 70 | substantive | Separates the PCA floor, full-rank issue and need for controls with the same anchors. Direct ablation numbers are unavailable in this thread. |
| [a1xJ](https://openreview.net/forum?id=lmBI0rWxso&noteId=GO3uUBmhPn) | 60 | mixed | Changes the denominator from sampled table to whole model. The asserted runtime overhead lacks measurement. |
| [PVFd](https://openreview.net/forum?id=lmBI0rWxso&noteId=Q5iZt5m0Bg) | 60 | substantive | Cross-checks original-space errors against cosine similarity and mixed baseline wins. Does not resolve which mechanism is responsible. |

<!-- checked pages=1-27 reviews=all discussion=all -->
