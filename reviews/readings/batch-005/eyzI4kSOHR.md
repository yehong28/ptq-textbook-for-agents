# CoNestQ — Coordinated Nested Quantization for Low-Bit LLM Deployment

Coverage | Paper: pp. 1–16 of 16 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 5 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=eyzI4kSOHR#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=eyzI4kSOHR) · [Chair](https://openreview.net/forum?id=eyzI4kSOHR&noteId=6OgOE0af8l) · [Reject](https://openreview.net/forum?id=eyzI4kSOHR&noteId=KmcvYxmPyo)

## What happens when the next request needs a different precision?

A deployment may want a single checkpoint with several quality levels. CoNestQ assigns each weight one 8-bit parent integer. Rounding a shifted parent and clipping yields each 3–8-bit child, with a shared scale and zero point. The method jointly chooses a clipping factor across widths, penalizes parent codes that disproportionately hurt one width, then carries separate GPTQ-style corrections for each width before synchronization every 128 channels (Eqs. 1–12, pp. 3–6).

A question from [s6yS](https://openreview.net/forum?id=eyzI4kSOHR&noteId=CWudr924A6) made the deployment claim much more precise. Table 4 (p. 8) lists 7.20 GB for the shared Llama checkpoint. Table 5 (p. 9) reports just 4.60 GB peak on the GPU at 3 bits. Where did the extra bit needed for rounding go? The [initial answer](https://openreview.net/forum?id=eyzI4kSOHR&noteId=iR8oDfff4Z) puts conversion on the CPU. Only the packed child moves to the GPU. The [follow-up](https://openreview.net/forum?id=eyzI4kSOHR&noteId=QQQ2xHz562) asks whether this happens every time. [It does](https://openreview.net/forum?id=eyzI4kSOHR&noteId=kiknNsaMZW). On Qwen3-8B, conversion, packing and transfer average 23.9 seconds for 3 bits and 32.4 seconds for 8 bits. Grouping requests by precision could amortize this, but the paper measures steady generation.

The [AnyBCQ comparison](https://openreview.net/forum?id=eyzI4kSOHR&noteId=w7G8mPiylF) favors CoNestQ’s Llama checkpoint size, 7.20 versus 13.46 GB, while AnyBCQ wins on all four models at 3 bits. The smaller peak reflects different resident state. The comparable MoBiQuant switching study remained a promise. Even the original Appendix C.3 (p. 16) contains placeholders for the GB convention and metadata inclusion.

## Which stages earned their complexity?

[sVHP](https://openreview.net/forum?id=eyzI4kSOHR&noteId=FS8yghHu2c) and s6yS both identified a missing row in Table 3 (p. 8). Removing a single component from the complete method does not show what MatGPTQ with calibration alone would achieve. The [requested control](https://openreview.net/forum?id=eyzI4kSOHR&noteId=cOM8AtjCwv) takes Llama mean perplexity from 43.18 to 24.31, versus 21.60 for the full method. On Qwen3-8B the sequence is 11.15, 11.10 and 10.99. The later stages have a better case for reducing increases in perplexity as bits rise. Even there, the two replies report different full-method inversion magnitudes for Qwen3-8B, 0.30% in the ablation and zero in the AnyBCQ table.

sVHP also caught incompatible units and a discrepancy between Eq. 11 and Algorithm 1 (p. 12). The authors specify **mean normalized excess** in place of the printed sum of raw squared errors, ε of 10⁻¹⁰, and a shared update beyond the current window. Removing the ordering penalty leaves mean perplexity near 11 but allows reversals.

[m3Ht](https://openreview.net/forum?id=eyzI4kSOHR&noteId=9EeYLaobd0) challenged limited novelty, rounding, abnormal baselines and the absence of reasoning and length tests. The [rerun](https://openreview.net/forum?id=eyzI4kSOHR&noteId=UX1iHThJMp) repeats the Qwen APL collapse without independently validating the architecture adaptation. Table 6 (p. 13) localizes extreme Llama GPTQ loss to C4. Reasoning remained untested. [m3Ht retained the score](https://openreview.net/forum?id=eyzI4kSOHR&noteId=fDwXpFVe3z) over significance.

The [chair](https://openreview.net/forum?id=eyzI4kSOHR&noteId=6OgOE0af8l) credited better consistency and recommended rejection. A reusable comparison prices three quantities separately — disk footprint, memory ready to serve the next request, and elapsed time to change state. Report all three against an explicit distribution of requests.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [s6yS](https://openreview.net/forum?id=eyzI4kSOHR&noteId=CWudr924A6) | 80 | substantive | Reconciles incompatible storage and peak figures and revisits how switching should be tested independently of the GPU. |
| [sVHP](https://openreview.net/forum?id=eyzI4kSOHR&noteId=FS8yghHu2c) | 70 | substantive | Identifies a missing calibrated base case in the component table. Removing one component from the full method cannot supply that comparison. |
| [m3Ht](https://openreview.net/forum?id=eyzI4kSOHR&noteId=9EeYLaobd0) | 60 | substantive | Pursues anomalous baseline behavior and adjusts the strength of the recommendation after reruns. Limited evidence of independent calculation. |

<!-- checked pages=1-16 reviews=all discussion=all -->
