# PowerStep — Memory-Efficient Adaptive Optimization via $\ell_p$-Norm Steepest Descent

Coverage | Paper: pp. 1–26 of 26 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 1 author reply and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=pyB4n82RVJ#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=pyB4n82RVJ) · [Chair](https://openreview.net/forum?id=pyB4n82RVJ&noteId=FVSLA16x3Y) · [Reject](https://openreview.net/forum?id=pyB4n82RVJ&noteId=txQoVNAdog)

## What must a known optimizer update earn empirically?

PowerStep accumulates heavy-ball momentum, then applies a coordinatewise signed power, usually with exponent 0.1. Magnitude ratios shrink and one buffer suffices. After the current full-precision update the implementation stores that buffer in 128-coordinate int8 blocks, each with a float32 scale. This costs 1.03125 bytes per parameter versus eight for two float32 moments (pp. 2–4, 16). Theorem 1 handles exact updates with neither weight decay nor clipping. The noise term can persist even with unbiased gradients. At the default exponent the coefficient is about 73,500 (pp. 23–26). The theorem gives little guidance about actual quantized training.

The strongest controlled evidence comes from three GPT-2-Medium seeds with identical data order, validation samples and 9,000 updates (Tables 5–6, p. 14). Validation losses average 2.9563 for AdamW, 2.9487 for full-precision PowerStep and 2.9484 for int8 PowerStep. State storage falls from 2.642 to 0.341 GiB per device in the last comparison. Separately measured peak allocation falls from 25.31 to 23.06 GiB with a reported 3.6% throughput cost (p. 5). That is about 9% less peak memory.

## Three distinct challenges

[Ftnc](https://openreview.net/forum?id=pyB4n82RVJ&noteId=8eSTfxmtbG) identifies an omitted Lion connection and questions the assumptions, training horizons and baseline tuning. The [authors](https://openreview.net/forum?id=pyB4n82RVJ&noteId=Fw4HBu9InL) acknowledge that Lion-K contains the update and Powerball already connects the geometry. The manuscript does include Muon hybrids, though validation differs, and the local nonuniform Adam codebooks differ from the standard implementation (pp. 16–19). The two uniform Adam divergences cannot establish a general failure of low-precision Adam.

[vugd](https://openreview.net/forum?id=pyB4n82RVJ&noteId=WbF7gZ4dxG) asks how momentum cancellation could supply reliable scaling and whether the evidence transfers beyond Transformers. Equation 15 (p. 17) shows attenuation of small relative perturbations away from zero. Precisely when cancellation makes a coordinate tiny, a blockwise absolute error can change its sign. The paper acknowledges this limitation and shows how the same-gradient bound misses divergent training paths. Only the [chair](https://openreview.net/forum?id=pyB4n82RVJ&noteId=FVSLA16x3Y) reports vugd’s eventual satisfaction with the explanation.

[aqCQ](https://openreview.net/forum?id=pyB4n82RVJ&noteId=BC2DKVLA0d) requests matched alternatives, peak allocation, throughput and longer training. At 235B total MoE parameters Table 1 reports 2.524 versus 2.525 loss after roughly 10.49 billion token positions. There are no corresponding peak or speed figures. The math evaluation uses separate fine-tuning checkpoints (pp. 20–21). The authors’ summary reports near-identical float32 state sizes to Adam-mini under different quality protocols. Its historical PowerStep losses also differ from Table 10 on p. 18.

The chair rejects over unresolved comparisons after the novelty concession. Additional Adafactor results and reviewer updates mentioned there are absent from the local thread. Page 10 discloses extensive AI assistance including proofs, experimental scripts and log analysis. The strongest next comparison would give both one-buffer or reduced-state alternatives equal precision and tuning budgets, then measure peak allocation and time to a common validation target.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Ftnc](https://openreview.net/forum?id=pyB4n82RVJ&noteId=8eSTfxmtbG) | 70 | substantive | Identifies a missing precedent the authors confirm and questions baseline precision. The manuscript does include a partial Muon comparison. |
| [vugd](https://openreview.net/forum?id=pyB4n82RVJ&noteId=WbF7gZ4dxG) | 60 | substantive | Identifies cancellation as a concrete challenge to the diagonal-scaling explanation. Its frequency and net cost remain unmeasured. |
| [aqCQ](https://openreview.net/forum?id=pyB4n82RVJ&noteId=BC2DKVLA0d) | 60 | substantive | Converts the large-model horizon to tokens and asks for system measurements at the same scale. The listed alternatives are proposals without matched results. |

<!-- checked pages=1-26 reviews=all discussion=all -->
