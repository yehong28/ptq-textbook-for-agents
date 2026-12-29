# Communication Efficient LLM Pre-Training with SparseLoCo

Coverage | Paper: pp. 1–23 of 23 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 16 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=gBppFpDjyW#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=gBppFpDjyW) · [Chair](https://openreview.net/forum?id=gBppFpDjyW&noteId=ZxMjZy3mmy) · [Reject](https://openreview.net/forum?id=gBppFpDjyW&noteId=C8MO04ueKX)

## Can sending less improve optimization?

SparseLoCo addresses language model pretraining across slow links. Workers run H local AdamW steps, add the parameter change with the specified sign to a decaying error buffer, transmit quantized large entries from each 4,096-element chunk and subtract what they sent (§3, Algorithm 1). The buffer replaces DiLoCo's outer momentum. At 512M parameters and H=15, a density of 3.12% gives loss 2.70 versus 2.76 for DiLoCo and 2.69 for synchronous AdamW. Each SparseLoCo message is 17.01 MB versus 512.40 MB for the eight-bit DiLoCo setup (Table 2). Two-bit values require position information too, about 6.6 bits per retained index for k=128 (Appendix G).

## What the reviews isolate

[Ag2i](https://openreview.net/forum?id=gBppFpDjyW&noteId=TQKSKHUpcR) questions the analogy to merging separately trained task models and asks why there is an interior optimum. The [authors](https://openreview.net/forum?id=gBppFpDjyW&noteId=emreSNuDbc) describe competition between momentum reinforcing what was sent and the residual storing what was omitted. [Their hypothesis](https://openreview.net/forum?id=gBppFpDjyW&noteId=uvAcAxNxqe) predicts little useful communication at very low density and little retained momentum at high density. Adding Nesterov at 3.12% worsens loss from 2.70 to 3.39 (Table 6). In a [separate run](https://openreview.net/forum?id=gBppFpDjyW&noteId=9dniAF7dVc), removing feedback worsens 2.91 to 3.11. These interventions support a useful interaction without proving its mechanism. Table 7's match between two and 32 bits at one setting cannot establish a common optimal density across precisions.

[aWwE](https://openreview.net/forum?id=gBppFpDjyW&noteId=qrChu6gXzl) requests clearer implementation details and a closer [DeMo comparison](https://openreview.net/forum?id=gBppFpDjyW&noteId=N53VJyqscW). [The reply](https://openreview.net/forum?id=gBppFpDjyW&noteId=Rd0DZLbovF) clarifies chunking and adds Appendix M. Table 8 suggests a component can change value with the optimizer. A cosine transform helps the single-step sign-based variant but hurts in the multi-step setting. The change in optimizer complicates attribution to H alone.

[sx44](https://openreview.net/forum?id=gBppFpDjyW&noteId=UPehKkzNHE) requests [wall-clock evidence](https://openreview.net/forum?id=gBppFpDjyW&noteId=xQ5SLkMjAH) and another model family. The [GPT-2 result](https://openreview.net/forum?id=gBppFpDjyW&noteId=Buo1r8vnUI) gives 2.89 versus 2.92 using transferred settings. The [deployment case](https://openreview.net/forum?id=gBppFpDjyW&noteId=5x4ztgDbsA) on p. 14 reports 12 seconds communicating versus about 270 computing at 8B. Appendix L simulates a different system. Neither gives a matched time-to-loss comparison.

## The risk of answering a design question with a convergence proof

[AinH](https://openreview.net/forum?id=gBppFpDjyW&noteId=hQv8yX5w3s) asks how H changes the interaction between feedback and selection. [The authors](https://openreview.net/forum?id=gBppFpDjyW&noteId=ZBofOGJ5cL) narrow scope to pretraining and add Appendix I. The [chair](https://openreview.net/forum?id=gBppFpDjyW&noteId=ZxMjZy3mmy) challenges the mismatch with the trained algorithm and the move from high probability to expectation. Appendix I takes β=1. Its proof also substitutes the squared norm of the average for Lemma 2's average of squared norms, a potentially much smaller quantity when workers disagree. Appendix J establishes an exact identity for dense momentum only.

Despite the [appeal](https://openreview.net/forum?id=gBppFpDjyW&noteId=x0Bm19JxP6) and [summary](https://openreview.net/forum?id=gBppFpDjyW&noteId=o0ebviwhK5), the design question survives. Track residual norms and alignment at fixed density across intervals. Table 13 already shows that at eight replicas, 3.12% beats 25% at H=15 and loses at H=100. Predict that reversal before tuning another model. Appendix N discloses author LLM language editing.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [Ag2i](https://openreview.net/forum?id=gBppFpDjyW&noteId=TQKSKHUpcR) | 70 | substantive | Challenges transfer of the merging intuition and connects the interior optimum to precision and scale. The exact requested sparsity intervention is ambiguous. |
| [aWwE](https://openreview.net/forum?id=gBppFpDjyW&noteId=qrChu6gXzl) | 60 | substantive | Checks the algorithm line reference and requests matched density curves for DeMo. Some requested distinctions were available in the appendix. |
| [sx44](https://openreview.net/forum?id=gBppFpDjyW&noteId=UPehKkzNHE) | 60 | mixed | Secures a model-family transfer test. The suggested fast local hardware may not expose the deployment bottleneck. |
| [AinH](https://openreview.net/forum?id=gBppFpDjyW&noteId=hQv8yX5w3s) | 60 | substantive | Asks how the number of local steps interacts with error feedback. The authors dispute the claimed DeMo precedent. |

<!-- checked pages=1-23 reviews=all discussion=all -->
