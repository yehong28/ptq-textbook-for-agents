# LatchQ — Latching onto Hot-Cache Query Interactions for KV Cache Quantization

Coverage | Paper: pp. 1–17 of 17 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: no archived chair report and no archived decision

[Manuscript](https://openreview.net/pdf?id=NqKt2d3j1s#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=NqKt2d3j1s) · Chair · Decision unavailable

## Which queries did the predictor and its target share?

LatchQ measures interactions while keys remain in a full-precision cache, then selects one of 25 clipping ranges before compression. Keys in a group share a range for each channel, so per-key differences can change the selection where a single positive multiplier could not (pp. 2–6). In Table 1, p. 7, Llama and Qwen both gain 0.8 points over KIVI-2 on eight LongBench tasks at 2.25 bits per dimension. Mistral gains 0.34 in Table 6. Page 10 discloses author use of AI for translation, editing, consistency checks on theory and methodological feedback.

[KPbp](https://openreview.net/forum?id=NqKt2d3j1s&noteId=7cz42qy5U6) spots the overlap in the headline 63% agreement. Appendix B.1, p. 15 compares selections on a shared full-precision trace across twelve windows. The oracle includes the observed queries. Figure 1 also shows a future-only oracle for likelihood, which answers a different question. Report agreement with disjoint future preferences against a candidate-frequency baseline, and the future loss incurred on disagreements. KPbp further distinguishes nominal storage from measured memory and reasoning task labels from actual long generations.

[Rxhd](https://openreview.net/forum?id=NqKt2d3j1s&noteId=VIn8cPlg7B) follows the schedule into Equations 10–11, pp. 13–14. Prefill uses all later prompt queries. Decoding sees at most the rest of a block, with none for its final key. A positive weight floor handles absent evidence mathematically. It cannot create observations. The short-block likelihood study partly addresses this problem. It leaves open the relative contributions during actual prompt and generation phases. At 32,768 tokens optimized prefill takes 15.258 versus 4.532 seconds and adds about 2 GB. The much smaller peak difference in Table 7 refers to another implementation. Both simulate storage in FP16 at batch one (pp. 16–17).

[Tp9T](https://openreview.net/forum?id=NqKt2d3j1s&noteId=Pvm6rTgMpn) distinguishes the diagonal approximation from replacing attention curvature with attention mass. The latter reverses how very high probabilities are weighted (p. 13). The reviewer reports ambiguous code terminology for the full variant. Separate code was outside this reading. Table 3, p. 8 shows uniform clipping collapsing MATH-500 from 39 to 23.06. Measuring key error, attention distortion and saturation would test the explanation. Match scale precision as well given the difference on p. 15.

The register lists withdrawal. There is no archived response or chair explanation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Rxhd](https://openreview.net/forum?id=NqKt2d3j1s&noteId=VIn8cPlg7B) | 70 | substantive | Traces evidence availability to block position and distinguishes temporary costs from packed storage. Understates the existing short-block likelihood test. |
| [Tp9T](https://openreview.net/forum?id=NqKt2d3j1s&noteId=Pvm6rTgMpn) | 80 | substantive | Reports checking supplementary naming against the mathematical variants and proposes separate controls for two approximations. The code observation remains unverified here. |
| [KPbp](https://openreview.net/forum?id=NqKt2d3j1s&noteId=7cz42qy5U6) | 70 | substantive | Identifies shared evidence in the agreement test while acknowledging the independent likelihood comparison. Long-generation transfer remains unmeasured. |

<!-- checked pages=1-17 reviews=all discussion=all -->
