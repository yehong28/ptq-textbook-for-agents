# AC-Scoreq — Amplitude-Coupled Scalable Complex 2-bit Residual Quantization for Efficient Vector Retrieval

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 14 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=qhAZfg9j2q#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=qhAZfg9j2q) · [Chair](https://openreview.net/forum?id=qhAZfg9j2q&noteId=BfmYzh4xN7) · [Reject](https://openreview.net/forum?id=qhAZfg9j2q&noteId=MgbB6K5mus)

## Does a useful feature deserve the bits?

AC-Scoreq aims to compress each database embedding independently and score transformed queries against packed codes. After orthogonal preprocessing, two real components form one complex coordinate. Each residual stage records an axis and sign. The final stage adds two bits per pair of complex coordinates for a zero, equal or one of two asymmetric amplitude patterns. The encoder alternates code choices and joint block-scale fits across stages (pp. 3–7, 12, 17–18). Three stages cost 414 bytes at dimension 768 versus 384 for PQ-8x, excluding cached norms (Table 19, p. 20). Each rate needs its own encoding.

[h99M](https://openreview.net/forum?id=qhAZfg9j2q&noteId=jabn69l2wc) notices the frozen-amplitude control removes both unequal magnitudes and the ability to suppress a pair. Every refinement control retains joint fitting. The authors’ [factorial test](https://openreview.net/forum?id=qhAZfg9j2q&noteId=c4td14vL9Q) keeps suppression and restores asymmetry. FIQA ModernBERT MSE falls from 0.06087 to 0.04762 and exact inner-product neighbor recall at ten rises 0.988 points. [Disabling joint fitting throughout](https://openreview.net/forum?id=qhAZfg9j2q&noteId=2J0N0ZwFcv) costs 6.816 points and 0.009603 relevance NDCG@10. The reviewer distinguishes those two outcomes. A change among equally relevant documents can spoil [neighbor overlap](https://openreview.net/forum?id=qhAZfg9j2q&noteId=FOJJxmku12) invisibly.

[7P6P](https://openreview.net/forum?id=qhAZfg9j2q&noteId=bRCzFLrvUE) asks whether the geometry on pp. 5–6 survives shared, quantized scales and whether the exact shapes, grouping and stage allocation matter. A [sufficient margin bound](https://openreview.net/forum?id=qhAZfg9j2q&noteId=vPSoSycnV9) explains when error preserves order. [Design comparisons](https://openreview.net/forum?id=qhAZfg9j2q&noteId=Iu8MI0Ofj7) favor the default angles for reconstruction, while endpoint shapes win both Qwen relevance comparisons in one seed. [Storage sweeps](https://openreview.net/forum?id=qhAZfg9j2q&noteId=YktcPodDQu) even put 32-coordinate blocks above the default on both Qwen models at fewer bytes. [7P6P raises their assessment](https://openreview.net/forum?id=qhAZfg9j2q&noteId=MyG8mEdty7) with generality unresolved.

The crucial [reruns, Tables 10–11](https://openreview.net/forum?id=qhAZfg9j2q&noteId=czHHEX4dpc), reverse the impression of Tables 3 and 10–13 (pp. 9, 16–18). Spending the shape bits on finer phase gives **lower MSE and higher exact inner-product recall in all six dataset–model cells**. All 18 paired query intervals for NDCG differences cross zero. The [chair’s](https://openreview.net/forum?id=qhAZfg9j2q&noteId=BfmYzh4xN7) statement about lower reconstruction error applies against restricted shapes, and reverses direction against extra phase. The [new AC64 results](https://openreview.net/forum?id=qhAZfg9j2q&noteId=W7LCVUwbhf) use centering and new codewords. They support a separate design.

## A workload estimate corrects the record

[6Zzm](https://openreview.net/forum?id=qhAZfg9j2q&noteId=TgW88valOD) estimates about 13 trillion floating-point operations and predicts roughly one second for the scan. Table 2 and Appendix E say 59.272 seconds over 400 queries. The [authors](https://openreview.net/forum?id=qhAZfg9j2q&noteId=ZDUNihqmp7) trace the timing to **467 queries**, CPU conversion and repeated transfers. With resident data, 400 queries and matched FP16-input scoring, AC takes 0.199 s versus PQ’s 0.233 s, mostly a decoder advantage. [Official FP32 Flat](https://openreview.net/forum?id=qhAZfg9j2q&noteId=gFGTwX8F0T) takes 0.848 s, faster than AC at FP32 input (0.936 s). This controlled test decodes for matrix multiplication. It cannot establish a speedup from direct packed scoring.

Page 10 discloses AI help with writing, literature and baseline implementations. The authors retract the blanket official-kernel description and [attribute TurboQuant’s 514 bytes](https://openreview.net/forum?id=qhAZfg9j2q&noteId=soNd7nFS8O) to local padding. Near-unit norms plausibly explain some identical scores. The rejection leaves two transferable controls. Restore a feature while holding its confounds fixed, then make it compete with the best alternative use of its budget.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [7P6P](https://openreview.net/forum?id=qhAZfg9j2q&noteId=bRCzFLrvUE) | 60 | substantive | Separates the shape principle from stage placement and grouping, then updates after tests. The update gives little indication which comparison mattered most. |
| [6Zzm](https://openreview.net/forum?id=qhAZfg9j2q&noteId=TgW88valOD) | 80 | substantive | Independently sizes the workload, predicts the corrected timing scale and cross-checks the official-kernel claim against AI disclosures. Its initial attribution to batch size alone was incomplete. |
| [h99M](https://openreview.net/forum?id=qhAZfg9j2q&noteId=jabn69l2wc) | 70 | substantive | Finds two interventions missing from a large ablation grid and a concrete MSE–ranking inversion. The review stops short of pricing a better use of the bits. |

<!-- checked pages=1-20 reviews=all discussion=all -->
