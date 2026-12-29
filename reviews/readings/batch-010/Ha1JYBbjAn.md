# When Per-Head KV Precision Helps — Interactions, Allocation, and Scale Timing

Coverage | Paper: pp. 1–41, all extracted text including references, all appendices. Supplementary run files were not independently executed | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Ha1JYBbjAn](https://openreview.net/pdf?id=Ha1JYBbjAn) · [Reject](https://openreview.net/forum?id=Ha1JYBbjAn&noteId=2VHWShg2PP)

## A ranking can work while its prediction of total damage fails

The authors ask whether isolated per-head loss increases add up, which side of a KV cache deserves precision, and whether calibrating a ranking beats upgrading the first layers. A Qwen3-1.7B sensitivity sweep needs 225 forwards per batch. Selection uses isolated damage at the starting bit width, distinct from measuring the gain of an actual upgrade in an already-compressed network [§2, p. 3](https://openreview.net/pdf?id=Ha1JYBbjAn#page=3). At two bits, joint loss increase divided by the sum of isolated increases is 3.29 on Qwen with symmetric coding and about three on Mistral with either code. At four bits the Qwen estimate is 1.04 with a 90% document interval of 0.91–1.18 [Table 1, p. 4](https://openreview.net/pdf?id=Ha1JYBbjAn#page=4). The low-bit discrepancy justifies scoring the assembled allocation. It does not identify the particular interaction causing it.

## What each reviewer would still need

- [N37b](https://openreview.net/forum?id=Ha1JYBbjAn&noteId=jsB6xxsS7A) valued the magnitude check, challenged the causal timing claim, and wanted evidence that the results change an established method's decisions on recognized tasks. [§8, p. 9](https://openreview.net/pdf?id=Ha1JYBbjAn#page=9) acknowledges KVTuner already tests complete configurations. The dynamic program here is an additive comparator. [Appendix A.5, pp. 26–27](https://openreview.net/pdf?id=Ha1JYBbjAn#page=26) does contain needle-style checks. With the answer withheld, Mistral K2/V4 beats uniform three on 4k real-text target NLL, loses on synthetic filler and has no resolved advantage at 8k. Real-text exact accuracy is near zero even in full precision. A benchmark where the reference succeeds reliably is a reasonable next requirement.
- [2kRc](https://openreview.net/forum?id=Ha1JYBbjAn&noteId=90EtylMNuZ) asked two precise questions. Freeze the 64 heads picked at 3.286 bits and test the same Qwen configuration on disjoint books. Then reproduce both the joint ratio and the measured-versus-static comparison in a serial cache. The −0.0436 nat advantage over upgrading the first eight layers in [Figure 3(a), p. 6](https://openreview.net/pdf?id=Ha1JYBbjAn#page=6) uses the selection documents. [Table A.1b, p. 22](https://openreview.net/pdf?id=Ha1JYBbjAn#page=22) reruns related min-max studies on new pools. Their new rankings and set overlaps demonstrate reselection. They do not answer this frozen symmetric-policy question.
- [gPUM](https://openreview.net/forum?id=Ha1JYBbjAn&noteId=gYmdgL0nTv) liked the paired static comparison and asked for a criterion predicting when measurement is worth paying for. On disjoint Mistral data, the first 16 layers at 2.75 bits give 0.0727 nats damage, versus 0.0952 for measured heads and 0.0835 for either layer grouping or exact optimization of the additive layer table [§6.2, p. 8](https://openreview.net/pdf?id=Ha1JYBbjAn#page=8). [Appendix A.4, p. 25](https://openreview.net/pdf?id=Ha1JYBbjAn#page=25) discloses another per-head readout of 0.0932 and shows a measured advantage at 3.5 bits with symmetric coding. Neither contrast isolates budget alone. [Appendix A.9, p. 38](https://openreview.net/pdf?id=Ha1JYBbjAn#page=38) reports that the proposed coherent clipping explanation failed its error-alignment probe.

## Test what information an implementation can actually see

Full-group scales can depend on future entries despite causal attention. Write-time prefix scales change both the available data and the number of distinct scales. Mistral K2/V4 minus uniform-three NLL is −0.165 for full groups, +0.018 for prefixes and −0.1612 in delayed serial group conversion [pp. 35–37](https://openreview.net/pdf?id=Ha1JYBbjAn#page=37). The latter two use only written tokens. Future access alone cannot explain the ordering. Final residual-inclusive costs of 4.444 modeled bits with a 16-bit residual also conceal length-weighted costs of 4.713 versus 4.529 for group and individual conversion [p. 38](https://openreview.net/pdf?id=Ha1JYBbjAn#page=38). The simulator retains floating-point buffers.

[The chair](https://openreview.net/forum?id=Ha1JYBbjAn&noteId=IPOtZ52kzF) shared the disjoint-data and causal-protocol concerns. No replies are archived. Separate three experiments in the textbook. Repeat selection on new data to test procedural repeatability. Freeze and transfer the chosen set to test portability. Replay both it and a static comparator through the intended write schedule to test deployment relevance. An especially useful falsification in [Appendix A.7, p. 34](https://openreview.net/pdf?id=Ha1JYBbjAn#page=34) replaces the retrieval anchor and finds the tail-loss gap persists. Remove the information a proxy purportedly requires before naming the ability it measures.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [N37b](https://openreview.net/forum?id=Ha1JYBbjAn&noteId=jsB6xxsS7A) | 70 | substantive | Separates the magnitude observation from the causal timing account and asks which established decisions would change. |
| [2kRc](https://openreview.net/forum?id=Ha1JYBbjAn&noteId=90EtylMNuZ) | 70 | substantive | Specifies the exact budget and frozen head set for a disjoint-book transfer test. Separates transfer from reselection. |
| [gPUM](https://openreview.net/forum?id=Ha1JYBbjAn&noteId=gYmdgL0nTv) | 60 | substantive | Asks how to decide prospectively when measuring head utility is worthwhile. No independent predictor supplied. |

<!-- checked pages=1-41 reviews=all discussion=all -->
