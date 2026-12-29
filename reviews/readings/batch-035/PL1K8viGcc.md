# Beyond Berry--Esseen: Loss-Aware Distortion Transfer for Randomized Hadamard Quantization
Coverage | Paper: archived extracted text pp. 1–17 of 17 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=PL1K8viGcc) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=PL1K8viGcc&noteId=jgLaWFgcMB)

## The loss can converge faster than the coordinate distribution

The method already exists. The authors ask how much expected squared reconstruction error changes when a symmetric nearest-centroid scalar quantizer sees a two-stage randomized Hadamard rotation instead of dense Haar. The distribution of a rotated coordinate can remain visibly discrete. Its discrepancy from Gaussian in a general distribution metric can be of order 1/√d, even while this particular loss differs from the dense-rotation loss by order 1/d at fixed bit width.

[Section 3](https://openreview.net/pdf?id=PL1K8viGcc#page=3) and [Appendix A.3–A.4](https://openreview.net/pdf?id=PL1K8viGcc#page=11) explain why. Equal second moments cancel the quadratic part. The remaining continuous piecewise-linear function is a weighted sum of distances to the midpoints between centroids. A zero-bias coupling replaces one signed weight by a uniform draw on its interval. On each smooth portion the difference between averaging endpoints and averaging the interval is second order. Only intervals containing a kink incur an extra term, controlled by anti-concentration. Summing yields a bound proportional to the sum of fourth powers of the weights. One random mixing stage brings the expected sum below 3/d for every fixed input. The second lets the proof apply this estimate. [Theorem 1](https://openreview.net/pdf?id=PL1K8viGcc#page=4) gives 56B/d with B the largest absolute centroid. A [one-bit basis example](https://openreview.net/pdf?id=PL1K8viGcc#page=14) attains asymptotic gap 2/(πd). Sharpness for other bit widths remains conjectural.

## What the reviewers challenged

- [XFT6](https://openreview.net/forum?id=PL1K8viGcc&noteId=YY7qO0TK9t) recognizes the stronger bound but asks why an existing transform is labeled as the paper's method and how the experiments guide choices. They flag compressed exposition, undefined terms, layout and extensive AI use. [Section 4.1](https://openreview.net/pdf?id=PL1K8viGcc#page=5) already tests the loss mechanism through exact sums for sparse patterns. The dither comparison changes codebook too. Its dense-rotation control shows much of the low-bit difference persists without changing rotation.
- [anEb](https://openreview.net/forum?id=PL1K8viGcc&noteId=07Rz3wEloF) identifies loose constants, expectation versus reuse of a single matrix, limited small-dimension guidance, missing learned rotations and the difference between vector error and feature discriminability. The ethics field is checked without a stated reason. The most consequential question is which distribution a deployment guarantee covers. For a matrix fixed in advance, some vectors rotate directly onto one coordinate. A guarantee averaging signs for each independently chosen input cannot be read as simultaneous control over all inputs for that matrix.
- [3VdU](https://openreview.net/forum?id=PL1K8viGcc&noteId=GKN5Yp3AUE) values the loss-specific argument, criticizes the lack of guidance through it and suspects extensive AI generation. Their premise that dense rotations always win needs qualification. The signed entries in [Table 3](https://openreview.net/pdf?id=PL1K8viGcc#page=15) include negative gaps.

The [authors' statement](https://openreview.net/pdf?id=PL1K8viGcc#page=8) explicitly credits an LLM with proposing and writing major proofs including Lemma 2 and Theorem 1, writing and executing experiment code, drafting text and checking references. Both concerns above address the submission. The [chair](https://openreview.net/forum?id=PL1K8viGcc&noteId=RfIhiBZX11) records no rebuttal and recommends rewriting around the mathematical result and its connection to evidence.

## Independent checks and textbook corrections

1. The proof of Corollary 2 divides by a claimed universal dense distortion lower bound of 4⁻ᵇ. For d = 2, b = 1 the scaled coordinate is √2 cos θ with uniform angle. The optimal symmetric centroid magnitude is 2√2/π. Distortion is 1 − 8/π² ≈ 0.1894, below 0.25. For d = 1 it vanishes and a relative gap is undefined. This challenges that proof and its unrestricted dimension wording, while leaving the absolute bound separate.
2. The [Table 5](https://openreview.net/pdf?id=PL1K8viGcc#page=15) five-family comparison excludes the equal two-sparse case in Table 3. At d = 1024 and b = 4, that case gives absolute gap 0.517/1024. Even the [Table 1](https://openreview.net/pdf?id=PL1K8viGcc#page=2) dense upper bound of π√3/(2 × 256) implies a relative gap of at least 4.75%. Restrict the 1.5% statement to its tested families. The fitted 0.6 × 4ᵇ/d heuristic also gives 2.4 at d = 64 and b = 4, far from a 41% penalty.
3. In [Table 7](https://openreview.net/pdf?id=PL1K8viGcc#page=16), four-bit SIFT recall is 0.498 for either rotation and 0.813 with 16 extra scale bits. In [Tables 8–9](https://openreview.net/pdf?id=PL1K8viGcc#page=17), four-bit two-stage Qwen perplexity is 208.22 on keys alone, 14.83 on values alone and 199.70 on both. Centering brings the combined result to 25.69. Channel-wise key coding reaches 15.87 at 4.00 total bits versus 4.25 for rotation. The [throughput test](https://openreview.net/pdf?id=PL1K8viGcc#page=7) stores dequantized values. Choose transform depth by input concentration and test decision quality separately across shared rotation seeds, especially on keys.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [XFT6](https://openreview.net/forum?id=PL1K8viGcc&noteId=YY7qO0TK9t) | 60 | substantive | Distinguishes an improved guarantee from a new algorithm and asks which choices it guides. Understates the existing exact sparse-input test. |
| [anEb](https://openreview.net/forum?id=PL1K8viGcc&noteId=07Rz3wEloF) | 60 | mixed | Identifies fixed-matrix reuse and discriminability as distinct concerns. Most scope issues already appear in the limitations and the ethics flag lacks explanation. |
| [3VdU](https://openreview.net/forum?id=PL1K8viGcc&noteId=GKN5Yp3AUE) | 50 | mixed | Recognizes the loss-specific argument but gives no proof check and overgeneralizes the direction of the gap. The AI concern targets the manuscript. |

<!-- checked pages=1-17 reviews=all discussion=all -->
