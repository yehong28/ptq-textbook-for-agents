# OCS+ — Improving PTQ with Outlier Translation

Coverage | Paper: pp. 1–11 of 11 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=12gMsxpu4G#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=12gMsxpu4G) · [Chair](https://openreview.net/forum?id=12gMsxpu4G&noteId=i3DmdIiTDG) · [Reject](https://openreview.net/forum?id=12gMsxpu4G&noteId=1gd3im15x4)

## How many values can the extra channel represent?

OCS+ spends width to extend the range of selected activation channels on fixed-precision hardware. Equations 5–10 (p. 5) duplicate a preactivation, subtract the old upper bound from the duplicate’s bias, and duplicate its downstream weights. With unsigned quantized ReLU, the shifted branch contributes zero throughout the inlier region. Once the original saturates, the duplicate carries the excess up to another full range. In contrast, halving before rounding and then doubling the result doubles the effective step on the entire channel.

Check the headline against the endpoints. At three bits each branch can output integer codes zero through seven. Their sum spans zero through fourteen, giving **15 distinct levels** at the original spacing. Figure 1 claims 16. More generally the two branches share a boundary, giving one fewer level than a full extra bit. The derivation also relies on what the shifted nonlinearity does below threshold. The ViT gains with GELU in Table 3 are useful empirical evidence, while an exact identity for GELU would need separate justification. Figure 2 and the example ending p. 4 are garbled in the archived text. This check uses the equations on p. 5.

## Is the wider model the right control?

Table 6 compares equal expansion under the same network-wise reconstruction. W2A2 MobileNet-v2 with half the eligible channels selected scores 39.15 versus 25.74 for reimplemented OCS and 26.42 for baseline NWQ. Table 8 compares a wider model trained from scratch and quantized with NWQ, scoring 32.02. Extra width alone in that training setup fails to reproduce the gain. Table 9 gives a practical alternative, with 35.79 at 30% expansion.

[jQCD](https://openreview.net/forum?id=12gMsxpu4G&noteId=wao1gV45MR) asks whether outlier identities persist across inputs and whether Table 1’s motivating test holds weights and clipping fixed. Increasing precision can change the spacing as well as the covered range. Page 4 also disagrees with its own table on the initial score and last bit width. A sharper test holds spacing fixed, measures the benefits of the translated branch on held-out samples and compares channel rankings across calibration draws.

[QVvG](https://openreview.net/forum?id=12gMsxpu4G&noteId=ifUwSLC7Od) requests the timing platform, software and a BRECQ comparison. Page 6 actually specifies ranking channels by summed activation in the recoverable interval. The weight rewrite suggests offline selection. Half the eligible channels need copies, which does not imply a 50% increase across the whole model.

[Rcu4](https://openreview.net/forum?id=12gMsxpu4G&noteId=1FkA6d5Ryy) also asks about speed. Table 7 times W4A4 at **20%** expansion, unlike the main 50% tests. Per sample, NWQ costs .16 ms, OCS and OCS+ .17 ms each. The OCS+ improvement over OCS is 70.10 minus 68.90, or 1.20 points, despite the 2.2 on p. 8. The most valuable missing result is timing the actual two-bit configurations along the expansion curve at equal hardware and batch size. The [chair](https://openreview.net/forum?id=12gMsxpu4G&noteId=i3DmdIiTDG) cites cost, novelty and incomplete comparisons, with no author response.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [jQCD](https://openreview.net/forum?id=12gMsxpu4G&noteId=wao1gV45MR) | 70 | substantive | Identifies the clipping-range confound in the motivating example and proposes cross-input sensitivity tests. Accepts the extra-bit description without counting endpoints. |
| [Rcu4](https://openreview.net/forum?id=12gMsxpu4G&noteId=1FkA6d5Ryy) | 50 | mixed | Flags the need for speed evidence and specific presentation errors. Does not engage with the existing timing experiment or distinguish its configuration. |
| [QVvG](https://openreview.net/forum?id=12gMsxpu4G&noteId=ifUwSLC7Od) | 60 | mixed | Asks for the actual timing stack and comparison with a method without duplication. Misses the selection criterion and equates local expansion with whole-model cost. |

<!-- checked pages=1-11 reviews=all discussion=all -->
