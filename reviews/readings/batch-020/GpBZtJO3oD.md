# NanoKV — High-Ratio KV Cache Compression for Autoregressive Video Generation

Coverage | Paper: pp. 1–25 of 25 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 11 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=GpBZtJO3oD#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=GpBZtJO3oD) · [Chair](https://openreview.net/forum?id=GpBZtJO3oD&noteId=JNE82qcevs) · [Accept](https://openreview.net/forum?id=GpBZtJO3oD&noteId=dW7OpLpEYY)

## Does the objective matter once any training is allowed?

NanoKV clusters historical tokens, then codes each residual across attention heads into low-dimensional INT4 coefficients. It aligns key decoders to frozen block outputs while training value codecs to reconstruct residuals after quantization. Fast approximates attention in selected lower dimensions with exact merging for the resulting logits (pp. 5–7 and 17–18). The shared pre-position storage and lifecycle changes on p. 12 precede codec comparisons. HY-WorldPlay’s 26.09× storage saving includes resident operators. Against KVTC the additional peak allocation gain is only 0.68 GiB in Figure 7, p. 13. Page 10 discloses author AI assistance with implementation, experiments, analysis and writing.

[4nVk](https://openreview.net/forum?id=GpBZtJO3oD&noteId=h0h0LfRne7) recomputes the accounting and sees that Table 2, p. 8 confounds a new objective with training the decoder at all. [Controlled 32× tests](https://openreview.net/forum?id=GpBZtJO3oD&noteId=vuwXpprCsA) find 17.24 dB without key training on HY, 17.28 with reconstruction, 18.99 with block alignment and 19.04 with both. On LingBot, reconstruction alone reaches 19.88 against 19.86 with both. Swapping the key and value strategies loses 1.45 dB on HY. Table 5, p. 14 actually omits key alignment for Matrix-Game, where LPIPS and VBench trail KVTC despite higher PSNR. [Turning it on](https://openreview.net/forum?id=GpBZtJO3oD&noteId=W3LkogZG6x) adds just 0.06 dB on a small panel. That reply also demonstrates batch four within 71.86 GiB where the original runs out at two. The [summary](https://openreview.net/forum?id=GpBZtJO3oD&noteId=WnLjThaLD1) mentions a KVTC batch comparison and follow-up absent from these notes.

[vjCw](https://openreview.net/forum?id=GpBZtJO3oD&noteId=dcTI5iflhg) asks whether effective storage and speed depend on retained history. [At eight latent frames](https://openreview.net/forum?id=GpBZtJO3oD&noteId=IDWW5cJ6Ia), text encoding sets the same 35.83 GiB peak across compressed alternatives. Fast starts beating the original at 16 among tested windows. On 509-frame revisits its LPIPS deteriorates from 0.2929 early to 0.4982 late. [Minute-long text generation](https://openreview.net/forum?id=GpBZtJO3oD&noteId=S369rVmFwa) preserves VBench closely despite falling reference PSNR. Removing value fitting costs only 0.03 dB in the 16× ablation. [Reviewer retains concerns](https://openreview.net/forum?id=GpBZtJO3oD&noteId=leiSeq3cDP).

[KC5Y](https://openreview.net/forum?id=GpBZtJO3oD&noteId=25ZR3M1Yqj) asks whether retained variance buys quality. [Joint PCA](https://openreview.net/forum?id=GpBZtJO3oD&noteId=ecXlsYXFgk) gains 3.52 dB over full spatial PCA while spending 2.07 versus 1.98 GiB. The [selection comparison](https://openreview.net/forum?id=GpBZtJO3oD&noteId=JnCspm0Pqr) and [prior distinctions](https://openreview.net/forum?id=GpBZtJO3oD&noteId=v9RRoZzqX1) clarify the need for per-model fitting and some manual refinement. [Recommendation rises while confidence falls to one](https://openreview.net/forum?id=GpBZtJO3oD&noteId=8qlZrdPcgz) given expertise and time limits. The [chair](https://openreview.net/forum?id=GpBZtJO3oD&noteId=JNE82qcevs) values capacity and similarity to matched rollouts, reserving judgment on long-horizon quality and speed. [Accepted](https://openreview.net/forum?id=GpBZtJO3oD&noteId=dW7OpLpEYY).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [4nVk](https://openreview.net/forum?id=GpBZtJO3oD&noteId=h0h0LfRne7) | 80 | substantive | Reports independent arithmetic checks, finds an omitted component and proposes equally trained controls. A per-metric loss need not defeat the storage trade-off. |
| [vjCw](https://openreview.net/forum?id=GpBZtJO3oD&noteId=dcTI5iflhg) | 70 | substantive | Separates history-window size from rollout duration and specifies reverse ablations. Gives little detail on remaining reservations after the tests. |
| [KC5Y](https://openreview.net/forum?id=GpBZtJO3oD&noteId=25ZR3M1Yqj) | 70 | substantive | Demands realistic projection charges and generation outcomes and openly narrows confidence. Acknowledges partial assessment of the late results. |

<!-- checked pages=1-25 reviews=all discussion=all -->
