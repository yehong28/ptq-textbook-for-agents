# LoopQ — Quantization for Looped Language Models

Coverage | Paper: pp. 1–22 of 22 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 4 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=Ww8nQMWeiH#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=Ww8nQMWeiH) · [Chair](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=G1B93dq03A) · [Accept](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=sB7sdxWido)

## How much of the recovery actually requires untying parameters?

Repeated applications of one transformer stack encounter different hidden states. Giving each application independent quantization parameters might help, but storing independent folded weights would sacrifice the compactness that motivates reuse. Proposition 1 (pp. 3, 14–16) shows the cost of sharing when optimal configurations disagree. Proposition 2 allows earlier error to amplify across repeated uses. Neither establishes how many parameters need to vary.

LoopQ learns loop-specific static activation scales. It estimates how much forcing each transformation to be shared would increase predictive loss, using a curvature approximation across loops. Six of 120 groups on Ouro 1.4B receive separate transforms, including all four linear groups in the final layer and two earlier key-cache groups (Appendices B.3 and C.1, pp. 17–19). A transition adapter gates the loop update and adds a projected low-rank correction. Joint calibration follows the entire recurrent computation, matching boundary states and terminal predictions (Eqs. 7–8, pp. 5–6).

Static W4A4 improves Ouro 1.4B’s five-task mean from 25.62% for the strongest static baseline to 59.09% (Table 1, p. 7). With KV4, LoopQ reaches 58.96%, versus 61.43% for independently calibrated unrolled FlatQuant at 2.83 versus LoopQ’s 1.13 GiB estimated model state (Tables 2–3, p. 8). Table 9’s 2.13× peak decode throughput uses separately selected concurrency (p. 22).

## The missing rungs in the comparison

[YmS7](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=KmzIGfynDm) requests a fully shared model given the same terminal objective and notes the small NVFP4 margin. The [authors](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=cKd7zrXHye) report that with scales and transforms shared, trajectory calibration still gives approximately 2.26 million LAMBADA perplexity on Ouro 1.4B W4A4KV4. Allowing scales to vary while retaining shared transforms brings it to 9.88 without an adapter. This sharply narrows what must be untied.

[9W35](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=XyzVNFJ33z) asks which objective trained the scale-only row. The [reply](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=C9hwX3CGXe) confirms MSE. The [reviewer reconstructs the sequence](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=uZcN63yAGt) from Table 2 and the new controls. With loop-specific scales, replacing MSE calibration with full trajectory calibration cuts LAMBADA perplexity from 143.87 to 9.88. Selectively untying transforms takes it to 9.59. The [authors agree](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=69sjbMrFCu) that trajectory calibration accounts for most of this recovery. The reviewer keeps the score because a proposed simple alternative uses four large gate/up groups, matching count while changing group types, and lacks downstream accuracy.

[J459](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=9qvktA1gSV) requests separate adapter effects and preparation costs. The [authors](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=1xMg03wVxd) give 9.23 with gating alone, 9.39 with the projected residual alone and 8.98 together. Calibration takes about eight hours on H200 including FlatQuant initialization. Joint optimization peaks around 70 GiB. [J459](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=zvrWXSkOAq) remains positive.

## What to retain

The [chair](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=G1B93dq03A) supports [acceptance](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=sB7sdxWido) for tackling repeated weight reuse. The striking result is conditional. A stronger calibration objective works with shared transforms once scales vary. Neither changing scales alone nor strengthening calibration alone explains the recovery. Compare both factors together before crediting an expensive selection mechanism.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [9W35](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=XyzVNFJ33z) | 80 | substantive | Establishes which loss trained the baseline and reconstructs the sequence of increments from old and new rows. |
| [J459](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=9qvktA1gSV) | 60 | substantive | Requests isolated adapter effects and preparation costs. Brief confirmation adds little process evidence. |
| [YmS7](https://openreview.net/forum?id=Ww8nQMWeiH&noteId=KmzIGfynDm) | 70 | substantive | Specifies how to hold the terminal objective fixed to test the need for unsharing. |

<!-- checked pages=1-22 reviews=all discussion=all -->
