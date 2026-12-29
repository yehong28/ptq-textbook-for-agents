# ScaleSweep — Accurate NVFP4 Post-Training Quantization of LLMs via Block Scale Initialization

Coverage | Paper: pp. 1–23, all extracted text including proofs and references. Extraction scrambles some fractions in Table 5 and chart labels. No independent verification of every certificate | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Ka6SGUebh5](https://openreview.net/pdf?id=Ka6SGUebh5) · [Reject](https://openreview.net/forum?id=Ka6SGUebh5&noteId=K4ee39ySte)

## A finite search with two different guarantees

Each block of 16 values shares an E4M3 scale. A tensor-wide scale is fixed first, leaving 126 positive finite scale choices per block. [Sections 4.1–4.2, pp. 4–6](https://openreview.net/pdf?id=Ka6SGUebh5#page=4) consider ordinary squared reconstruction error and a diagonal, importance-weighted version. For weights the importance is input channel energy. The analogous scores for queries, keys and values use statistics of other tensors.

The main analytical gain comes from eliminating scales. [Lemma 4.1 and Appendix B.1, p. 13](https://openreview.net/pdf?id=Ka6SGUebh5#page=13) note that when the scale is sufficiently large, all used reconstruction values are also available at half that scale. [Appendix B.3, pp. 15–17](https://openreview.net/pdf?id=Ka6SGUebh5#page=15) lower-bounds the unweighted optimum by trading improvement on the largest coordinate against the worst possible damage on the other 15, with finite certificates for the remaining ratios. The proposed unweighted sweep visits offsets −3 through +7 from the rounded-down base. [Lemma 4.3, p. 6](https://openreview.net/pdf?id=Ka6SGUebh5#page=6) states a size and range condition. Applying the continuous halving argument at the smallest FP8 scales also calls for checking representability.

The default weighted sweep uses −8 through +7. Page 6 explicitly makes the lower cutoff empirical. The abstract and conclusion overstate its guarantee. For a simple check of our own, take normalized block entries 6 and 1/16, padding the rest with zeros. Assign weight zero to 6 and one to 1/16. The base is 1, and the smallest searched scale is 1/2. Its smallest positive FP4 reconstruction is 1/4, so the weighted entry rounds to zero throughout the window. A legal scale of 1/8 represents 1/16 exactly. A perfect empirical downstream ablation could not prove universal preservation here.

## Why the reviewers split on the contribution

**[JTVY](https://openreview.net/forum?id=Ka6SGUebh5&noteId=rCgktvMR7m)** credited the finite certificates and useful throughput but identified the weighted cutoff problem. The reviewer asked for missed-optimum frequency and objective gaps by tensor type, whether query and key weights are calibrated or dynamic, and how they approximate attention output error. [Appendix D, p. 18](https://openreview.net/pdf?id=Ka6SGUebh5#page=18) fixes the global scale at calibration. That alone leaves the timing of importance estimation unresolved. [Figure 3, p. 8](https://openreview.net/pdf?id=Ka6SGUebh5#page=8) reports downstream recovery under different windows on one model. It cannot answer the per-block question. The review also requests comparison to ScaleSearch and H-Scale under the same candidate count, global scales, data and backend.

**[Weqx](https://openreview.net/forum?id=Ka6SGUebh5&noteId=g0gPeeyPXI)** praised the bounds for both objectives, a reading contradicted by the authors' own caveat. The more useful concerns were off-diagonal channel interactions, downstream alignment and robustness to calibration domain. [Table 9, p. 20](https://openreview.net/pdf?id=Ka6SGUebh5#page=20) changes Llama 3.1 8B's aggressive GPTQ GSM8K result from 77.33 to 80.21 with math calibration, while the five-task average moves from 67.35 to 67.79. This leaves the proposed domain mixture open. A new number format would need a fresh grid argument, even if the blockwise search transfers.

**[Byw3](https://openreview.net/forum?id=Ka6SGUebh5&noteId=GPCqALVQMx)** praised the lower-bound analysis and still gave the lowest rating. Both Byw3 and JTVY contest the [related-work description, p. 3](https://openreview.net/pdf?id=Ka6SGUebh5#page=3) of ScaleSearch as attention-only. They describe overlapping weight and activation search. The authors compare mainly to AbsMax and 4/6. Byw3 also asks about Triton parallelism and input reuse. Equal element counts at different shapes and against different latency baselines do not isolate that mechanism.

## Read the endpoints separately

Accuracy uses simulation on L40 GPUs. In [Table 3, p. 7](https://openreview.net/pdf?id=Ka6SGUebh5#page=7) the most aggressive Llama 3.1 GPTQ mean rises from 66.09 with 4/6 to 67.35. Yet [Table 12, p. 23](https://openreview.net/pdf?id=Ka6SGUebh5#page=23) shows Qwen3-8B GPTQ with weights, activations and cache at 72.61 versus 73.55 for AbsMax. On Blackwell [Table 4, p. 9](https://openreview.net/pdf?id=Ka6SGUebh5#page=9) weighted search retains about 94% of output throughput while [Table 10, p. 20](https://openreview.net/pdf?id=Ka6SGUebh5#page=20) gives 2.07× operator latency at batch one. These can coexist. The [chair](https://openreview.net/forum?id=Ka6SGUebh5&noteId=gtkTOqArbQ) cites overclaiming and weak comparisons with no rebuttal. Keep the textbook's warning about lexical counts. The novelty concern appears inside genuine praise for a narrower mathematical contribution.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [JTVY](https://openreview.net/forum?id=Ka6SGUebh5&noteId=rCgktvMR7m) | 70 | substantive | Identifies the weighted cutoff problem and asks how often the reported search can miss an optimum. |
| [Weqx](https://openreview.net/forum?id=Ka6SGUebh5&noteId=g0gPeeyPXI) | 50 | mixed | The channel interaction concern is useful, but the review credits a stronger bound than the authors claim. |
| [Byw3](https://openreview.net/forum?id=Ka6SGUebh5&noteId=GPCqALVQMx) | 60 | substantive | Separates appreciation of the bound from the disputed account of prior search. The score alone is uninformative. |

<!-- checked pages=1-23 reviews=all discussion=all -->
