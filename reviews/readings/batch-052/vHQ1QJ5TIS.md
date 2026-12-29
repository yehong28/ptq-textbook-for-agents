# Spiking Brain Compression | A repeatable calibration failure

[Submission](https://openreview.net/pdf?id=vHQ1QJ5TIS#page=1) · [Rejected](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=DVZLq84F4j) · 18 extracted pages

[Equations 8–12](https://openreview.net/pdf?id=vHQ1QJ5TIS#page=4) seek to preserve spike timing. The constant surrogate yields the Gram matrix of temporally filtered inputs. It is exact for the stated [no-spike quadratic](https://openreview.net/pdf?id=vHQ1QJ5TIS#page=5), while the underlying neuron can reset. [r3WQ](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=VoSISL6OyD) elicits the [computational rationale](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=qRePKLyHRE) for sharing curvature across outputs and the distinction between allocating sparsity and selecting weights. The reported synaptic operations are a proxy. [jdYP](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=Ymu4BvYV1v) gets a [real transformer pruning comparison](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=TPA6Fb6WCL). At 75% sparsity the advantage is 50.91 versus 49.31 on ImageNet. Quantization is a separate test on three smaller tasks. At two bits the [advantage over GPTQ](https://openreview.net/pdf?id=vHQ1QJ5TIS#page=9) ranges from 1.30 to 28.11 points.

[x8f5](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=vhlLLiGboJ) separates calibration set size from distribution. The [answer](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=rgl1u4UkAB) changes only size. At 10, 90, 900 and 9,000 total CIFAR10-DVS samples, [Table 8](https://openreview.net/pdf?id=vHQ1QJ5TIS#page=18) yields 49.64, 61.90, 63.84 and 64.04. The largest within-setting SD is 1.27. Small variation among draws at a fixed size can coexist with a 14.40-point cost of shrinking the set. Fix the compression level explicitly and report the smallest size within a declared loss of the plateau.

[ekBv](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=jqya2Pegwp) credits neurogenesis and multi-stage training absent from the method. The [answer](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=9eLyH8SeTK) points to existing large-scale tests. The [chair](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=fZQNFyIMA9) repeats part of this concern. Ask which surrogate approximations change the actual one-shot decision. Set aside the invented training stages. The [code and seeds](https://openreview.net/pdf?id=vHQ1QJ5TIS#page=16) are external.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [jdYP](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=Ymu4BvYV1v) | 70 | substantive | Cross-checks two claims and Appendix B.2 against the tested models. Overlooks the small fully connected network in describing coverage. |
| [x8f5](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=vhlLLiGboJ) | 60 | mixed | Separates calibration size and shift, credits an architecture result before the added test. No audit of the new numbers. |
| [ekBv](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=jqya2Pegwp) | 50 | mixed | Confident positive on absent mechanisms, misses existing ImageNet timing. Transformer question survives. Inattention, a mix-up and generation all remain possible. |
| [r3WQ](https://openreview.net/forum?id=vHQ1QJ5TIS&noteId=VoSISL6OyD) | 70 | substantive | Traces the handoff between LAMPS and masking, checks the missing zero point and the surrogate choice. No direct implementation check. |

<!-- checked pages=1-18 reviews=all discussion=all -->
