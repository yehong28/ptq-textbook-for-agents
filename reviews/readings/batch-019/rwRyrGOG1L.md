# NormSub: Normalization-Affine Subspace Adaptation for Quantization Recovery
Coverage | Paper: archived extracted text pp. 1–21 of 21 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 8 author responses, 2 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=rwRyrGOG1L) · ICLR 2027 · [Accepted](https://openreview.net/forum?id=rwRyrGOG1L&noteId=cPy5XYeAtw)

## Which part of the recipe survives?

[Sections 3.1–3.4](https://openreview.net/pdf?id=rwRyrGOG1L#page=4) ask where to spend a tiny trainable budget, then whether to rebuild the graph. Figure 3 matches 299,008 scalars and 200 updates on Qwen3-8B W2A4KV4. The competing sparse weight updates remain floating point at evaluation. Figure 4 shows local discrepancies can grow alongside output recovery. [Appendix B](https://openreview.net/pdf?id=rwRyrGOG1L#page=17) gives exact cancellation of scale and shift under fixed BatchNorm statistics plus a residual. RMSNorm lacks the bias and the Jacobian projection describes a local surrogate. Neither result selects this subspace uniquely.

[Algorithm 1](https://openreview.net/pdf?id=rwRyrGOG1L#page=7) first optimizes affine parameters against labels and teacher logits on a disposable quantized graph, restores floating weights with the compatible affine state, repeats PTQ and runs a fresh optimizer. After scale fusion these can be new identity-initialized coordinates. [Table 3](https://openreview.net/pdf?id=rwRyrGOG1L#page=8) gives 49.62 → 56.47 → 58.05 six-task mean for Qwen W2 baseline, Post and full. Post already edges full on Llama W3. [Appendices A–G](https://openreview.net/pdf?id=rwRyrGOG1L#page=14) separate dense from post-only MoE and QAT, including OOQ-Freeze W2A4 falling from 67.42 to 62.81 on CIFAR. Evaluation uses simulated quantization. The authors disclose LLM assistance with writing and code on p.21.

## What changed in discussion?

- [cdBF](https://openreview.net/forum?id=rwRyrGOG1L&noteId=i1cxPRd0yY) asked for the candidate pool, provenance across tables, equal updates, variance and full costs. The [first answer](https://openreview.net/forum?id=rwRyrGOG1L&noteId=xoCTP5ChIg) reveals the top gradients were selected within 8 times the budget on one block. [Part two](https://openreview.net/forum?id=rwRyrGOG1L&noteId=LLSNM0UPOB) corrects the Llama W2 baseline from 18.07/50.56 to 23.0/62.8 under QuaRot+GPTAQ. Withhold stage conclusions there until all rows are reconciled. ImageNet drew from training data for 200 steps per stage. The observer schedule and Table 9 branch budgets remain unresolved.
- [xvEt](https://openreview.net/forum?id=rwRyrGOG1L&noteId=7rmgDqIr7q) asked whether transfer changes the optimum or simply gets more steps. [Matched endpoints](https://openreview.net/forum?id=rwRyrGOG1L&noteId=aeefRVHzhU) on Qwen W3 reverse by backend. GPTQ favors Post-400 over 200+200 on WikiText, 9.74 vs 10.51, while ResComp/GPTAQ favors the split, 9.92 vs 10.64. The graphs change between stages. No trajectory evidence establishes a better minimum. W4A4 was promised. [Prior work comparison](https://openreview.net/forum?id=rwRyrGOG1L&noteId=jHJNcS4YBz) changes both coordinates and schedule.
- [1xGh](https://openreview.net/forum?id=rwRyrGOG1L&noteId=TptArhPA8v) distinguished learned diagonal gains from native normalization, questioned the vision budget and requested tuned rates, seeds, transfer and LoRA. [Authors](https://openreview.net/forum?id=rwRyrGOG1L&noteId=KZTFcHWnqM) confirm C4 to WikiText transfer and shared rates. LoRA and independent seeds remain open. The second PTQ dominates construction at 55 of 58.2 additional minutes on W3 GPTQ.
- [CmGE](https://openreview.net/forum?id=rwRyrGOG1L&noteId=IkMAcD0cXn) spotted duplicate Qwen W3 perplexities. [Correction](https://openreview.net/forum?id=rwRyrGOG1L&noteId=foFc0zv6yS) verifies 9.92/15.34 for ResComp Full only for perplexity. The [decisive experiment](https://openreview.net/forum?id=rwRyrGOG1L&noteId=Ct68EufrjW) holds coordinates, graph, teacher, optimizer and data fixed. CE plus teacher KL beats moment matching on both corpora in four configurations, including 15.45/21.96 vs 22.15/29.59 for W2 ResComp. [CmGE](https://openreview.net/forum?id=rwRyrGOG1L&noteId=GTzCQqv6gn) explicitly credited this control in raising the score to 3 and recommended optional Pre. [Authors](https://openreview.net/forum?id=rwRyrGOG1L&noteId=qrSP4NBP4z) agreed, promising another family, seeds and task tests.

Following a [discussion prompt](https://openreview.net/forum?id=rwRyrGOG1L&noteId=MDJhQJZIrE), the [chair](https://openreview.net/forum?id=rwRyrGOG1L&noteId=mJoiYYnTru) required incorporation of changes. Teach the matched loss intervention first. The split schedule needs backend-specific justification against a tuned stopping point, especially since ResComp Post already worsens from step 200 to 400 on one trajectory.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [cdBF](https://openreview.net/forum?id=rwRyrGOG1L&noteId=i1cxPRd0yY) | 70 | substantive | Distinguished table provenance from contradictions and elicited the screening pool and observer caveat. No independent rerun. |
| [xvEt](https://openreview.net/forum?id=rwRyrGOG1L&noteId=7rmgDqIr7q) | 60 | substantive | Contrasted the two stage rankings and proposed a trajectory test. Endpoint comparisons leave dynamics open. |
| [CmGE](https://openreview.net/forum?id=rwRyrGOG1L&noteId=IkMAcD0cXn) | 80 | substantive | Detected a real duplicate, reassessed the loss intervention and separately retained the cost objection. The new evidence is single-seed. |
| [1xGh](https://openreview.net/forum?id=rwRyrGOG1L&noteId=TptArhPA8v) | 70 | substantive | Identified the coordinate change induced by rotation and the generic projection argument. Tuned comparisons remain missing. |

<!-- checked pages=1-21 reviews=all discussion=all -->
