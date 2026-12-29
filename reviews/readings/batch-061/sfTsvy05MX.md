# LL-VQ-VAE — Learnable Lattice Vector-Quantization For Efficient Representations

Coverage | Paper: pp. 1–14 of 14 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 1 author reply and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=sfTsvy05MX#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=sfTsvy05MX) · [Chair](https://openreview.net/forum?id=sfTsvy05MX&noteId=FvA611ct6K) · [Reject](https://openreview.net/forum?id=sfTsvy05MX&noteId=akaXacKXWo)

## When does a large vocabulary count as failure?

The authors want an image autoencoder with cheap discrete representations. They replace separately learned embedding vectors with a learned spacing per latent coordinate. Initialization and a penalty encourage a target vocabulary size without enforcing an upper bound (§§3.1–3.3, pp. 3–5). The resulting layer needs only 64 learned parameters at the chosen dimension. Figure 1's caption says K, but Table 1 and the parameterization imply D. The tension is between the cost of storing the quantizer and the information carried by its output.

For the target of 512 on FFHQ, Table 2 (p. 7) lists 36 embeddings for ordinary VQ, 87,982 for its moving-average variant and 1,405 for the proposed method. The latter achieves reconstruction error 0.0018 against 0.0063 and 0.0033. If embeddings are distinct indices from a fixed 512-entry dictionary evaluated once, the moving-average count is impossible. Counting vector values across a moving training trajectory could yield a large number, but this would measure a different property from the size of a frozen vocabulary. The paper never resolves this ambiguity.

## Four readings of a thin empirical result

[hAk9](https://openreview.net/forum?id=sfTsvy05MX&noteId=JqgkTWYOg6) asks for a downstream generative prior, a stronger trained baseline, reproducible counts, longer training and an explanation of the unbounded penalty in Eq. 7. The table reports 79, 231 and 85 minutes for the proposed method, ordinary VQ and moving-average VQ. The surrounding ratios instead use 84, 235 and 86. The review's suspicion that especially fine discretization may explain the result has support in Table 3. The dense setting attains 0.0006 while leaving vocabulary size unreported. A mathematical incentive for arbitrarily large spacing does not by itself predict rapid divergence within five epochs.

[qZdA](https://openreview.net/forum?id=sfTsvy05MX&noteId=sf563cRfaY) asks for clearer notation, motivation for the chosen structure, the exact distortion metric and clarification of the penalty sign. Reducing spacing increases the number of possible representatives in a fixed range, explaining why smaller parameter magnitudes can produce denser codes. [4UQJ](https://openreview.net/forum?id=sfTsvy05MX&noteId=Tuc2Obh61u) requests aligned visual comparisons, initialization and coefficient definitions, and more quantitative results. The captions give Figure 4 a distinct purpose as a dense comparison. Tables 4–5 (p. 12) already extend evaluation to Celeb-A and Fashion-MNIST. [yCAH](https://openreview.net/forum?id=sfTsvy05MX&noteId=Bc5lSYnoO8) asks how spacing ensures reuse and whether a single target and five epochs establish resistance to collapse. Those additional datasets still use the same target.

The [authors](https://openreview.net/forum?id=sfTsvy05MX&noteId=Mw14KpXjvJ) acknowledge ongoing experiments and decline revision. The [chair](https://openreview.net/forum?id=sfTsvy05MX&noteId=FvA611ct6K) values the idea but rejects for clarity and validation. One critic, 4UQJ, actually scores above threshold. For a more decisive experiment, freeze each encoder and quantizer, report held-out symbol frequencies, actual encoded bits per image and distortion, then compare generative models given the same training budget. Uniformly spaced representatives can still receive highly unequal traffic.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [hAk9](https://openreview.net/forum?id=sfTsvy05MX&noteId=JqgkTWYOg6) | 70 | substantive | Cross-checks the timing arithmetic and code counts, inspects the loss and identifies an omitted downstream task. A rapid collapse remains conjectural. |
| [qZdA](https://openreview.net/forum?id=sfTsvy05MX&noteId=sf563cRfaY) | 60 | mixed | Distinguishes quantizer design choices and perceptual metrics. Confuses sparsity of coefficients with spacing between codes. |
| [4UQJ](https://openreview.net/forum?id=sfTsvy05MX&noteId=Tuc2Obh61u) | 60 | mixed | Requests a matched visual comparison and precise labels for Table 3. The review overlooks available quantitative evidence in the appendix. |
| [yCAH](https://openreview.net/forum?id=sfTsvy05MX&noteId=Bc5lSYnoO8) | 60 | substantive | Separates sharing a representation from evidence of balanced usage and questions the single target. Does not supply a measurement protocol. |

<!-- checked pages=1-14 reviews=all discussion=all -->
