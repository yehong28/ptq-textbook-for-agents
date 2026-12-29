# UDA-SVD: Upstream- and Downstream-Aware Low-Rank Approximation and Adaptive Rank Allocation for LLMCompression
Coverage | Paper: archived extracted text pp. 1–23 of 23 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 2 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=tZvulD2yEV) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=tZvulD2yEV&noteId=C0NddQWg5X)

## What quantity does one extra rank buy?

UDA-SVD studies low-rank compression adjacent to PTQ. The authors want the statistic used to reserve capacity for a layer to represent the error its solver will actually remove. [Sections 3–4, pp. 3–7](https://openreview.net/pdf?id=tZvulD2yEV#page=3) distinguish a module's reconstruction on current input X from recovery of the reference output on X + D, where D is the input discrepancy accumulated upstream. The two quadratic targets combine into W(X + βD) with β = α/(1 + α). A damped diagonal second moment of output gradients weights the rows. The resulting two-sided transformation admits an exact truncated SVD for fixed statistics. Its next squared singular value is the local gain from adding one rank. [Appendices A–C, pp. 13–17](https://openreview.net/pdf?id=tZvulD2yEV#page=13) distinguish that proxy from model Fisher, specify loss reduction and damping, and exhibit a counterexample to optimal allocation by gain per parameter with unequal costs. [Algorithm 1, p. 23](https://openreview.net/pdf?id=tZvulD2yEV#page=23) refreshes current activations between groups but holds the full-precision output metrics fixed. The singleton output and down groups cannot redistribute their budgets.

[Table 1, p. 8](https://openreview.net/pdf?id=tZvulD2yEV#page=8) gives an instructive mismatch. At 60% of targeted weight parameters, LLaMA-3-8B WikiText-2 perplexity falls from 159.78 with SAES-SVD to 96.10, while the seven-task mean rises just 46.22 to 46.81 and HellaSwag slips 44.14 to 43.29. [Tables E.3–4, p. 21](https://openreview.net/pdf?id=tZvulD2yEV#page=21) show why the controls matter. Holding the joint metric fixed and changing allocation at seed 42 improves Qwen3-8B from 46.88 to 48.30. Holding dynamic allocation enabled and adding compensation plus weighting across three seeds instead moves Qwen from 49.08 to 48.12. Those experiments estimate different effects.

## What reviewers could establish

Both reviewer follow-ups refer to replies absent from the archived JSONL and Parquet (parent OKr2bu6Nrq for hGPv and parent 3cWxG58NTy for 1vjV). The accessible manuscript ends its results at Table E.5. The rebuttal experiments below are secondhand.

- [1vjV, score 2](https://openreview.net/forum?id=tZvulD2yEV&noteId=cMqlrTd6xw) liked the derivation and multi-budget tests but wanted offline compression cost, cross-block allocation, larger models and matched comparisons to SVD-LLM V2 and Swift-SVD to establish distinct value. [The follow-up](https://openreview.net/forum?id=tZvulD2yEV&noteId=mdWuZzuvTN) credits timing and scale experiments yet keeps the score. The reported peak was for inference, leaving calibration and SVD peak memory open. The reviewer flags possible reuse of Swift-SVD figures, incompatible six-task averages and identical seven-task gain vectors on 32B and 70B at 40% with no seed spreads. These are requests for a matched rerun and provenance, not established causes of the discrepancies. A rationale for grouping also leaves its opportunity cost unmeasured.
- [hGPv, score 1](https://openreview.net/forum?id=tZvulD2yEV&noteId=Nfi2xAKWPn) questioned novelty over SAES-SVD and Fisher-weighted predecessors, Qwen evidence and selection of β. [Appendix D, p. 18](https://openreview.net/pdf?id=tZvulD2yEV#page=18) explains the apparent 39.21 versus 38.82 mismatch at 40% through different seed sets. [The follow-up](https://openreview.net/forum?id=tZvulD2yEV&noteId=hvB5NErkJg) acknowledges clarification and more calibration results while questioning statistical separation, prior two-sided whitening, and whether β was chosen per model, layer or benchmark. [Table E.2, p. 20](https://openreview.net/pdf?id=tZvulD2yEV#page=20) gives Qwen3-8B 39.21 ± 0.16 versus 39.16 ± 0.45. Paired seed differences would be more informative than these separate dispersions.
- [aKBb, score 2](https://openreview.net/forum?id=tZvulD2yEV&noteId=wdrwu1ymlc) valued the coherent solver but challenged joint necessity using the Qwen reversal. Suggested diagnostics include effective rank and damping scale, equivalent baseline tuning, task-mixture overlap and corpus-only calibration, whole-model retention, compression time, the actual timed kernel path and the perplexity–accuracy gap. The reviewer's narrow gain range outside LLaMA-3 overgeneralizes. At 40% LLaMA-1-7B improves 39.83 to 41.52 in Table E.2. [Appendix C.4, p. 17](https://openreview.net/pdf?id=tZvulD2yEV#page=17) explicitly evaluates quality after dense write-back. Figure 3's 1.29–2.37× acceleration needs confirmation on the same factorized artifact used to verify quality.

[The chair](https://openreview.net/forum?id=tZvulD2yEV&noteId=hG74TnImiB) cites incremental novelty, uncertain Qwen gains and unresolved protocol and numerical issues in recommending rejection.

## Correction for the textbook

Keep the local solver and qualify the allocation argument. Multiplying one module's output metric by a positive constant preserves every fixed-rank solution but rescales that module's bid for capacity. This gives a direct test for PTQ budget allocation too. Freeze candidate reconstructions, sweep only relative module normalization, and compare the induced rankings with held-out marginal loss reductions when swapping equal-cost increments. If rankings are unstable while each local solution stays fixed, investigate cross-module calibration before designing a better solver.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [1vjV](https://openreview.net/forum?id=tZvulD2yEV&noteId=cMqlrTd6xw) | 70 | substantive | Distinguishes difficulty implementing cross-block allocation from evidence about its value after the response. |
| [hGPv](https://openreview.net/forum?id=tZvulD2yEV&noteId=Nfi2xAKWPn) | 70 | substantive | Follows the choice of the weighting parameter into a layerwise comparison with the closest predecessor. |
| [aKBb](https://openreview.net/forum?id=tZvulD2yEV&noteId=wdrwu1ymlc) | 70 | substantive | Uses the Qwen reversal to propose rank and damping diagnostics under equivalent tuning. |

<!-- checked pages=1-23 reviews=all discussion=all -->
