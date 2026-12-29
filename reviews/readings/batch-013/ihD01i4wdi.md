# QKSieve — Query-Key Balanced Mixed-Bit Retrieval for Efficient Long-Context Attention

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=ihD01i4wdi#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=ihD01i4wdi) · [Chair](https://openreview.net/forum?id=ihD01i4wdi&noteId=VBOByfedaO) · [Reject](https://openreview.net/forum?id=ihD01i4wdi&noteId=qvEmme1fai)

## A score index and the price of using it

QKSieve keeps every original key and value resident. Its purpose is to read fewer of them at each decode step. The prompt supplies sparse samples of keys and the final eight query positions. Two transforms preserve unquantized inner products and balance the regularized moments (Eqs. 2–8, p. 4). A finite search then spends 240 bits per key, including scales, to reduce the squared error in scores. It optimizes within-band terms. Equation 32 (p. 20) bounds the missing cross terms, and the ranking proof there concerns exact proxy top-k. Sampled thresholds introduce a separate selection error.

Quant recomputes attention on original entries at the chosen positions. Robust adds an estimate of the omitted normalization and value numerator using current proxy scores and a rank-16 INT4 value sketch (Eqs. 13–16, p. 5). With that addition, auxiliary storage grows from 5.86% to 7.47% of FP16 K+V. If omitted values have the same conditional mean as selected ones, even substantial missing mass need cause no output error. A noisy tail estimator could then hurt (Eqs. 22–24, p. 6).

## What exactly wins?

[iTkg](https://openreview.net/forum?id=ihD01i4wdi&noteId=l1ydQFTSLD) asks why the coordinate construction is necessary and how the algorithm runs. The [reply](https://openreview.net/forum?id=ihD01i4wdi&noteId=ZKWsofJ5Ep) defines the eigenvalue floor needed for inverse square roots and gives a compact example. Under query second moments of four and one, equal unit key errors along those axes produce a fourfold difference in expected squared score error. The revised figures and algorithm cited there belong to a later version.

[P6Hz](https://openreview.net/forum?id=ihD01i4wdi&noteId=XloHkC9X9s) wants an identifiable advantage over competitors. The [reply](https://openreview.net/forum?id=ihD01i4wdi&noteId=1pjQ8bVcJS) shows 75.70% versus 47.90% exact top-2% recall against a FIER reference on Qwen at 32K. Retained mass differs less, 87.30% versus 81.61% (p. 18). On three-model matched-budget LongBench the order even reverses slightly, 99.77% versus 99.86% retention for Robust versus FIER (Table 7). Robust beats the authors’ FIER implementation in complete MHA attention time, without a whole-model comparison to its released runtime. The [reviewer](https://openreview.net/forum?id=ihD01i4wdi&noteId=LeZOrb1281) maintains the score because the paper still leaves the reader to choose the important comparison.

[kw7u](https://openreview.net/forum?id=ihD01i4wdi&noteId=KhLcVQK6ap) asks for novelty beyond SAKI, calibration stability and a direct price for tail correction. The [authors](https://openreview.net/forum?id=ihD01i4wdi&noteId=4k50IPPJss) credit the same full-rank algebra and identify the remaining choice between, for example, three four-bit bands and four bands at 4/4/2/1 bits. At late teacher-forced positions, exact selection itself captures only 85.83% of prompt mass versus 84.21% for the frozen index (p. 16). The [paired correction tests](https://openreview.net/forum?id=ihD01i4wdi&noteId=3xDd7fc9lK) show +1.40 retention points on Qwen and −0.89 on Mistral at 2% on 160 prompts each. The separate Llama GQA test adds 12.64 ms/token at 32K with an NLL interval including zero.

## Check physical feasibility first

The [chair](https://openreview.net/forum?id=ihD01i4wdi&noteId=VBOByfedaO) cites novelty and practical GQA performance in the [rejection](https://openreview.net/forum?id=ihD01i4wdi&noteId=qvEmme1fai). Native Qwen Robust runs at 0.893× dense speed (Table 14). A further accounting question affects Table 3. With the stated 32 KV heads, width 128 and FP16, 128K tokens require 2 GiB per layer for K+V alone. A 24 GB RTX 3090 cannot hold even 13 such layers. Clarify sharding, placement and which layers actually retain that history before relying on the whole-model 128K result. The single-attention-call benchmark does not face that same capacity issue.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [P6Hz](https://openreview.net/forum?id=ihD01i4wdi&noteId=XloHkC9X9s) | 70 | substantive | Reconsiders the distinction from competitors after a concrete recall comparison and still finds the positioning unclear. |
| [iTkg](https://openreview.net/forum?id=ihD01i4wdi&noteId=l1ydQFTSLD) | 60 | substantive | Pinpoints the missing construction and numerical detail, with little trace of further checking. |
| [kw7u](https://openreview.net/forum?id=ihD01i4wdi&noteId=KhLcVQK6ap) | 70 | substantive | Identifies which algebra overlaps SAKI and asks for the marginal price of correcting the tail. |

<!-- checked pages=1-20 reviews=all discussion=all -->
