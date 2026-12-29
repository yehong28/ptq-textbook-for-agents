# Progressive Binarization with Semi-Structured Pruning for LLMs

Coverage | Paper: pp. 1–12 of 12 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 14 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=FQ8KX1pxeo#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=FQ8KX1pxeo) · [Chair](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=tyo0YMmoBI) · [Reject](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=KmFaA7S4SL)

## What does progressive optimization buy?

PBS²P chooses how many weights per group of eight to keep in each layer by ranking input-output cosine changes. An inverse-Hessian score fixes the final support. The algorithm prunes in stages and repeatedly refits binary scales and centers (pp. 4–6). Table 4 (p. 9) makes the refits worth investigating. LLaMA-7B WikiText2 perplexity falls from 14.43 with a one-shot procedure to 10.78. For the fine selection rule alone, switching from Wanda gives only 10.89 to 10.78. Page 10 discloses author LLM polishing. The extraction ends at references on p. 12, without the submitted supplement cited for derivations, proof and additional results. Figure 4 already covers PTB and C4 in part.

## Which details change the conclusion?

[6aYr](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=jhgkaen2Z3) questions innovation, hardware formats, tuning, mask ordering and cost. [The authors](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=KQFgvnozG7) defend interleaving and cite a possible hardware mapping. They [report 1.9 to 18 hours for 7B to 65B](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=bNm8BSIqBY) and assert little difference across orders without numbers. The target ±1 rule appears on p. 5. The [recap](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=SZHQV7wDRE) claims measured acceleration at five and six retained weights. Its underlying [reply to hctq](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=r4qKOzpVSt) specifies **four**.

[hctq](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=duYW0li0eL) also asks about iteration count, newer tasks and calibration. That reply gives 58.4% versus 71.3% full precision on Qwen3-8B and near-identical LLaMA-2-13B accuracy with two corpora. The [recap](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=ItIXc9p6UW) still omits iteration sensitivity. [zycs](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=3AtzcGIipq) elicits [sequential calibration, cosine values and block-size results](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=T6MiMz9mDm), plus [Qwen perplexity, extra baselines and a conceptual SparseGPT comparison](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=cXGFUSQ2zx). The shifted reciprocal already in archived Eq. 6 remains undefined at exactly −1, far outside the reported sample. Broader architectures are prospective. [zycs requests 6](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=44yIP4Alim), [acknowledged by the authors](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=sdFpkxj8n9).

[CQVV](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=4kvnboIiF4) recognizes classical Optimal Brain Surgeon and asks about dimensions, rounding, cost and importance. [Alternative rankings](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=IwiRASzIgF) give similar perplexities at higher cost. [Adaptive allocation](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=35MEZcRUNq) improves LLaMA-3-8B from 33.74 to 17.45. Similar outcomes alone cannot establish the [recap’s ranking agreement](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=KS2EEKVNc4). Despite the [author summary](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=HhW4ZPmfEZ) and [two](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=8LS3HvXWBa) [invitations](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=lmsSdW5P0a), only zycs updates. The [chair](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=tyo0YMmoBI) rejects on novelty and untested formats.

## Two missing controls

Equation 4 yields a vector as the authors explain. Yet differentiating Eq. 2 row by row makes the derivative of the masked center equal to the row mask. Equation 4 instead uses ones and a masked target. Show the exact objective and compare progressive fitting against solving the final two-parameter least-squares problem directly on the same support.

Count mask bytes. Representing arbitrary four-of-eight supports independently requires distinguishing 70 possibilities per group. Even ideal fixed-rate packing across many groups adds roughly 0.77 bits per original weight to 0.5 sign bits before residuals and scales. Equation 9’s nominal 0.55 cannot establish physical storage. Measure serialized bytes and speed for each actual adaptive mixture.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [6aYr](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=jhgkaen2Z3) | 60 | mixed | Identifies the gap between tested and claimed formats and asks about order. Misses the written allocation rule. |
| [CQVV](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=4kvnboIiF4) | 70 | substantive | Distinguishes inherited theory from new evidence and elicits cross-model ablations. The 2.5× slowdown compares against BiLLM, whereas ARB-LLM takes 76 minutes. |
| [hctq](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=duYW0li0eL) | 60 | substantive | Separates calibration source from sample count and zero-shot coverage from perplexity. Leaves the proposed iteration sensitivity range open. |
| [zycs](https://openreview.net/forum?id=FQ8KX1pxeo&noteId=3AtzcGIipq) | 70 | substantive | Gets consequential answers about sequential inputs, prior art and block size and changes recommendation. The numerical concern applies at a different endpoint in the archived equation. |

<!-- checked pages=1-12 reviews=all discussion=all -->
