# TAKE — Task-Aware Chunked KV Cache Eviction for Efficient Long-Context LLM Prefill

Coverage | Paper: pp. 1–17, all extracted text including references, with captions for the heat maps | Reviews: 3/3 | Discussion: 9/9 archived responses and comments, chair report and decision

[ICLR 2026 manuscript · kMLfUshPwo](https://openreview.net/pdf?id=kMLfUshPwo) · [Reject](https://openreview.net/forum?id=kMLfUshPwo&noteId=hJrmxQ5KuV)

## What survives a change in the question?

TAKE attacks peak memory before the first generated token. Ordinary chunking preserves the causal prefix if every prior key and value is available [Appendix A, p. 12](https://openreview.net/pdf?id=kMLfUshPwo#page=12). TAKE evicts between chunks. It scores tokens per head using a moving average of queries computed from task tokens appended to each chunk. One middle layer selects indices for the earlier layers, which keep a larger budget until the last chunk [Eqs. 6–13, pp. 4–5](https://openreview.net/pdf?id=kMLfUshPwo#page=4). The equivalence proof stops applying at the first eviction.

On Llama at 512 positions per layer, [Table 2, p. 9](https://openreview.net/pdf?id=kMLfUshPwo#page=9) shows why a component can appear useless in isolation. Delaying alone leaves LongBench at 26.46. The probe alone reaches 45.89 and the pair 47.45. On 64k needle retrieval, delay adds 11.8 points with a probe and zero without. This identifies an interaction for this scoring rule. It leaves open how much comes from knowing the instruction span, how much from averaging queries and how much from extra temporary storage.

## Tests the reports elicited

- [UKFZ](https://openreview.net/forum?id=kMLfUshPwo&noteId=ASaHEk5Tgq) asks for chunked SnapKV, the actual no-probe control, instructions at the start, multi-hop questions and a depth sweep. [The reply](https://openreview.net/forum?id=kMLfUshPwo&noteId=NJainCYeJY) describes local trailing queries as a SnapKV approximation. In deployment the authors use template markers to extract the instruction, a stronger assumption than simply copying the last tokens [§4.2, p. 5](https://openreview.net/pdf?id=kMLfUshPwo#page=5). They cite HotpotQA, task-dependent warm-up depth and an existing SARATHI reference, distinguishing OmniKV transfer chunks. A template-free test and an instruction-only probe with zero averaging would still be informative.
- [RBkD](https://openreview.net/forum?id=kMLfUshPwo&noteId=FTwWQ3i6vI) asks about InfiniPot, Locret, RULER, changed questions and a layerwise comparator. [The first answer](https://openreview.net/forum?id=kMLfUshPwo&noteId=4oelb0qR6t) compares a published InfiniPot number at a different budget and sets trained Locret aside. More revealing, TAKE-2048 falls from 94.35 at 4k to 27.45 at 32k on RULER. Arbitrary strings are a proposed cause. Without a full-cache curve or matched semantic replacements, that explanation is open. [The second answer](https://openreview.net/forum?id=kMLfUshPwo&noteId=KDJ4oMmr7u) proposes a complete CPU backup and reselection for later questions. This changes the memory and latency contract. FastKV still processes full shallow states. Raising the warm-up budget from 1,024 to 8,192 moves LongBench from 46.07 to 47.52.
- [SHwH](https://openreview.net/forum?id=kMLfUshPwo&noteId=6RMvmhTJcl) explicitly ties the score to missing chunk sensitivity, also asking about reasoning, decoding, consumer GPUs and LongBench v2. [The sweep](https://openreview.net/forum?id=kMLfUshPwo&noteId=iFnME4W1j9) changes chunk size from 2,048 to 8,192, peak memory from 17.55 to 20.32 GB and latency from 27.8 to 28.6 s with scores spanning only 0.28. LongBench v2 medium falls from 27.8 to 21.7. Decoding remains proposed. After [asking which methods were pooled](https://openreview.net/forum?id=kMLfUshPwo&noteId=OM3CipnFBe), receiving [per-method numbers](https://openreview.net/forum?id=kMLfUshPwo&noteId=VvUH02igJE), the reviewer [reports raising 4 to 6](https://openreview.net/forum?id=kMLfUshPwo&noteId=AxBMlfVs4H). The [chair](https://openreview.net/forum?id=kMLfUshPwo&noteId=VlnLXk2CYr) notes the other two did not engage further. SnapKV already appears in [Table 1](https://openreview.net/pdf?id=kMLfUshPwo#page=8), so count the clarified control separately from a fresh comparison.

## Transfer

Separate fitting, retrieval and reuse. At 128k the measured 18.99 versus 48.91 GB includes 16.07 GB of weights. The advertised 8.9% remaining applies after subtraction [§5.3, p. 7](https://openreview.net/pdf?id=kMLfUshPwo#page=7). Measurements on H800 establish a capacity estimate for 24 GB, leaving device latency open. [Appendix B](https://openreview.net/pdf?id=kMLfUshPwo#page=13) estimates attention and selection operations only. Test two disjoint questions over the same prefix and time any recovery. [Appendix D](https://openreview.net/pdf?id=kMLfUshPwo#page=17) discloses author writing assistance including GPT-5, unrelated to reviewer provenance.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer UKFZ](https://openreview.net/forum?id=kMLfUshPwo&noteId=ASaHEk5Tgq) | 70 | substantive | Designs a displaced instruction example and probes the missing comparator. Overlooks the existing SARATHI reference. |
| [Reviewer RBkD](https://openreview.net/forum?id=kMLfUshPwo&noteId=FTwWQ3i6vI) | 70 | substantive | Distinguishes peak allocation, trained alternatives and losses under a changed query. Near-perfect RULER performance was an expectation. |
| [Reviewer SHwH](https://openreview.net/forum?id=kMLfUshPwo&noteId=6RMvmhTJcl) | 70 | substantive | Specifies a three-axis ablation, obtains per-method numbers and reports a score change. The device question remains partly unanswered. |

Additional thread records · [Authors 11](https://openreview.net/forum?id=kMLfUshPwo&noteId=yJ3VX19G3W) · [Authors 12](https://openreview.net/forum?id=kMLfUshPwo&noteId=zRV526cPm2)

<!-- checked pages=1-17 reviews=all discussion=all -->
