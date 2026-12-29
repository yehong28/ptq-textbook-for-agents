# ClusComp — A Simple Paradigm for Model Compression and Efficient Finetuning

Coverage | Paper: pp. 1–32 of 32 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 16 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=YZEzVR5awV#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=YZEzVR5awV) · [Chair](https://openreview.net/forum?id=YZEzVR5awV&noteId=7EZK35e68X) · [Reject](https://openreview.net/forum?id=YZEzVR5awV&noteId=IywDTZaNvs)

## Why a small model can have a large working set

ClusComp maps short weight vectors to shared centroids via k-means. Fixed 16-bit indices allow training of the floating-point centroids, first by matching block outputs on 128 sequences, then optionally by next-token recovery or task-specific tuning (§3.2). This is vector quantization even when each centroid remains at high precision. Equation 3 counts index and codebook bits per original weight. It says little about the data each processor must access to decode a tile of weights.

[dutm](https://openreview.net/forum?id=YZEzVR5awV&noteId=jVMPewdw0I) does the arithmetic. At five coordinates and 65,500 centroids, one table occupies 655,000 bytes in 16-bit storage, larger than the cited L1 cache even before indices. This is a reason to measure throughput, although it does not establish how much of the table each tile touches. The [authors implement a fused kernel](https://openreview.net/forum?id=YZEzVR5awV&noteId=R3WkKLw1cs), report 1.29× and 1.17× FP16 throughput at roughly two bits and clarify Figure 1 measures compression time. [dutm welcomes the implementation](https://openreview.net/forum?id=YZEzVR5awV&noteId=vtH7UaPklq) and still recommends publication. The reviewer would concentrate on the lowest-bit regime, where slower execution may be preferable to a faster unusable alternative.

## Two reviewers together suggest a better implementation

[h5Zw](https://openreview.net/forum?id=YZEzVR5awV&noteId=viGHxcqp6D) asks whether the codebook itself can be quantized, why fewer bits sometimes win and how much cluster count matters. The [authors separate established block reconstruction from their contribution](https://openreview.net/forum?id=YZEzVR5awV&noteId=gA583CRHHO). Their [additional tests](https://openreview.net/forum?id=YZEzVR5awV&noteId=GVdzO41SdQ) show near-constant perplexity at eight-bit centroids, moderate losses at four bits and collapse at two (Table D.3). Table D.4 finds a larger vocabulary preferable at similar storage before reconstruction. The proposed noise explanation for the accuracy reversal remains untested. [h5Zw moves to five](https://openreview.net/forum?id=YZEzVR5awV&noteId=8OQxBofmXu).

[wLyR](https://openreview.net/forum?id=YZEzVR5awV&noteId=3U56rfyh50) asks about recent baselines and activation-aware salience. [Tables D.1–2](https://openreview.net/forum?id=YZEzVR5awV&noteId=L5Zsb5NXbg) add SqueezeLLM and AdaDim. The [new Wanda analysis](https://openreview.net/forum?id=YZEzVR5awV&noteId=UR7PI4Ri9Z) limits the general trend to three of seven projection types (Fig. D.6). [wLyR raises the score](https://openreview.net/forum?id=YZEzVR5awV&noteId=1rtWA5agv2) but asks about speed. [Smaller tables on RTX 3090](https://openreview.net/forum?id=YZEzVR5awV&noteId=CQThUjZuSw) yield 1.40× and 1.22×. A [later optimized kernel on A6000](https://openreview.net/forum?id=YZEzVR5awV&noteId=30x15AjS0D) reaches a reported 2.10× and 1.81× for Llama 2 7B and 70B at 1.86 bits. Changing hardware complicates attribution. A 70B FP16 reference needs roughly 140 GB just for weights. The replies leave its placement on a 24 or 48 GB device unexplained.

## What the decision obscures

[ZEQz](https://openreview.net/forum?id=YZEzVR5awV&noteId=Di1iNmdCfI) asks whether tuning centroids harms generalization. The [additional epoch](https://openreview.net/forum?id=YZEzVR5awV&noteId=I03LkFqG6C) lowers MMLU from 47.0 to 46.4 and AGIEval from 26.5 to 26.1. This checks sensitivity to training duration. It leaves retention versus an equally tuned adapter open. [The score stands](https://openreview.net/forum?id=YZEzVR5awV&noteId=tkNvtCot7b).

The [chair](https://openreview.net/forum?id=YZEzVR5awV&noteId=7EZK35e68X) emphasizes throughput above two bits and missing evidence at one bit. The visible thread contains more support than the decision summary suggests. The timing tables establish neither domination above two bits nor speed for the 1.14-bit Llama 3 70B result, where recovery changes accuracy from 39.7 to 51.4 against 75.4 full precision (Table 4). Reconcile recovery volume first. Section 4.2 gives 16M tokens, §B.3 implies 4.2M and Table B.1 implies 33.6M. Measure quality and speed on the same recovered checkpoint against alternatives that fit on the same hardware.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [dutm](https://openreview.net/forum?id=YZEzVR5awV&noteId=jVMPewdw0I) | 80 | substantive | Computes table size, elicits a kernel and reframes the evaluation after seeing timings. The asserted disadvantage above two bits lacks a matched benchmark. |
| [h5Zw](https://openreview.net/forum?id=YZEzVR5awV&noteId=viGHxcqp6D) | 70 | substantive | Identifies the 2.01 versus 2.14 bit reversal and proposes compressing the codebook itself. The new tests do not measure variance in that reversal. |
| [wLyR](https://openreview.net/forum?id=YZEzVR5awV&noteId=3U56rfyh50) | 70 | substantive | Connects activation salience to a weakness in the kurtosis argument and follows up on the measured kernel improvement. Additional plots do not establish causality. |
| [ZEQz](https://openreview.net/forum?id=YZEzVR5awV&noteId=Di1iNmdCfI) | 60 | mixed | Separates memory benefits from latency and raises retention after tuning. Freezing a backbone does not guarantee retention with the adapter enabled. |

<!-- checked pages=1-32 reviews=all discussion=all -->
