# Quality Recovery for Quantized KV Caches via Low-Rank Attention Adaptation

Coverage | Paper: pp. 1–10, all extracted text including references | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · FYmK6zNgGt](https://openreview.net/pdf?id=FYmK6zNgGt) · [Reject](https://openreview.net/forum?id=FYmK6zNgGt&noteId=ZCAHRHSgWj)

## What can be fixed after a cache format is locked?

The authors take a deployed packing rule as given. Distill the same model running a floating cache into low-rank Q/K/V updates with packed reads in the forward pass and straight-through gradients. An NF4 base can keep the updates separate. The experiment freezes the base and representation, counts metadata and residual windows, and reconstructs into framework attention. It tests a storage-compatible correction, leaving fused decoding open [§§3.1–3.4, pp. 2–3](https://openreview.net/pdf?id=FYmK6zNgGt#page=2). In [§4, p. 4](https://openreview.net/pdf?id=FYmK6zNgGt#page=4), floating refers to the cache even on NF4 bases. Short reset windows, training budgets and supervision differ across models.

At four bits TinyLlama's PPL rises from 10.3988 to 10.7228, then falls to 10.5471 with QKV. Gemma QK closes 75.96% of a larger gap, with 137–158 nonfinite updates skipped per seed [Table 1, p. 5](https://openreview.net/pdf?id=FYmK6zNgGt#page=5). Budget-matched QKV leads other attention placements on two models, while KIVI and KVarN each have one selected run. KVarN improves test PPL by just 0.0165 [Table 2 and §5.3, p. 6](https://openreview.net/pdf?id=FYmK6zNgGt#page=6).

## What the challenges changed

- [aqte](https://openreview.net/forum?id=FYmK6zNgGt&noteId=67uI2mvkb2) thought the method worked but found the missing preliminaries, motivation and cost evidence consequential. Why specialize LoRA here, and would online updating help? [The authors](https://openreview.net/forum?id=FYmK6zNgGt&noteId=E3ndEefHAS) pointed to fixed kernel support and the read/write interface. Merged dense weights cost within ±2% in their measurements. Sixty online updates gave 50.6% against 52.3% static on 581 examples, with the paired interval spanning zero. [aqte](https://openreview.net/forum?id=FYmK6zNgGt&noteId=d28xUfiqQD) acknowledged rewriting and overhead data and held the score.
- [ZLUe](https://openreview.net/forum?id=FYmK6zNgGt&noteId=PDXb1eHWtg) valued absolute outcomes and placement controls, asking what fixing the format bought over LLM-QAT, LR-QAT and KV-Distill given limited long-context evidence. [The reply](https://openreview.net/forum?id=FYmK6zNgGt&noteId=TiHosnzJZO) distinguished which weights or stored state change. Calibration ranged from 4.5–4.9 minutes on TinyLlama to 11–20 hours on Llama. Reported 3.7 and 14.0 GB training peaks cover only the first 50 TinyLlama and Gemma updates. [The follow-up](https://openreview.net/forum?id=FYmK6zNgGt&noteId=QevV7lGdp3) encouraged future incorporation.
- [MwXB](https://openreview.net/forum?id=FYmK6zNgGt&noteId=Kr9qUeiKt4) valued exact format checks and paired outcomes, then asked for cheap and strong alternatives, general regression tests, instability diagnosis, measured overhead and a capacity stress test. [The comparison](https://openreview.net/forum?id=FYmK6zNgGt&noteId=YHIYzT45zW) changes the placement claim. On TinyLlama, norms close 29%, QKV 54%, **all-linear LoRA at the same 1.15M parameters 73%**, full QAT about 100%. One memory-matched GEAR implementation loses to the starting model. [The detailed response](https://openreview.net/forum?id=FYmK6zNgGt&noteId=SB6CPRMKam) reports up to 11.4% decode overhead on explicit NF4 adapters, isolates a replayed FP16 key-scale gradient overflow fixed by FP32, and shows Llama MMLU improving but LongBench slipping from 18.20 to 17.97. The original [Table 5, p. 8](https://openreview.net/pdf?id=FYmK6zNgGt#page=8) single-needle decline disappears when the missing RULER answer prefix is restored. All conditions reach 100%. The response replaces four tasks with two. Retire that original aggregate as transfer evidence.

## Separate improvement, recovery and causation

[The chair](https://openreview.net/forum?id=FYmK6zNgGt&noteId=gP0JZuWQNC) records three unchanged rejects over novelty, magnitude, late evidence and presentation. Its shorthand about absent two-bit retrieval recovery needs precision. [Tables 3–4, pp. 7–8](https://openreview.net/pdf?id=FYmK6zNgGt#page=7) show 99.823% PPL-gap closure after 20M tokens, yet only 11–12/180 on fresh prompts against zero packed and 170 floating. That is a reproducible gain and a practical failure. The [rank-96 extension](https://openreview.net/forum?id=FYmK6zNgGt&noteId=SB6CPRMKam) gets 9/180 on a different suite at 40M tokens. A more informative intervention switches only the damaged operand in the unadapted model. Low-bit keys alone give 0/180, low-bit values alone 158/180. Prioritize key precision in this setting. This does not prove that more training cannot help.

Before scaling a correction, compare unrestricted placement at equal trainable size, audit prompts with a floating control, and replace one corrupted component at a time. Check paired fixes and breaks alongside absolute residual loss. The [submitted discussion, p. 9](https://openreview.net/pdf?id=FYmK6zNgGt#page=9) predates the extra tests and revised section numbers.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [aqte](https://openreview.net/forum?id=FYmK6zNgGt&noteId=67uI2mvkb2) | 60 | mixed | Questions why specialized adaptation is warranted and what it costs. The extensive exposition requests carry less weight. |
| [MwXB](https://openreview.net/forum?id=FYmK6zNgGt&noteId=Kr9qUeiKt4) | 60 | substantive | Asks for cheaper and stronger recovery alternatives and for regressions beyond the target. No independent run. |
| [ZLUe](https://openreview.net/forum?id=FYmK6zNgGt&noteId=PDXb1eHWtg) | 60 | substantive | Identifies close training alternatives under a fixed format and questions the longer-context case. The acknowledgment is brief. |

<!-- checked pages=1-10 reviews=all discussion=all -->
