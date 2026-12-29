# What disappears when we demand high confidence in an older review?

[Four-year comparison](reviewers.md) · [Parallel exercise on 22 papers from 2027](exclusions.md) · [Reasons for the estimates](../reviewer-evidence.md)

Among 398 rejected papers from ICLR 2024–26, 20 have no report surviving the strict filter. Eighteen have at least one consequential review whose human-led estimate falls below 70%. The detector training paper at entry 1010 has all reports rated mixed. All three graph-search reports at 1029 stop at procedural issues. The technical checks there are our own. No additional paper disappears here due to a documented concern. In particular, the interface warning in 1090 is in a report that already fails both tests.

The following exercise deliberately ignores every reviewer's authority. Each link gives the source pages, the full argument in context, the individual judgments and the discussion. The calculations use published numbers. The proposed experiments are open tests.

## What did the denominator buy?

| Paper | Observation independent of reviewer identity | Next test |
|---|---|---|
| [60 · MoTE](d/lnF1grFlBK.md) | On the five tasks shared by the before and after tables, a 4.32-point lead splits into 0.62 at the start and 3.70 from unequal losses. One model quantizes a shared branch at four bits and the other uses three-bit GPTQ. | Compare finished systems at one price. Separately apply the same intervention to both when claiming robustness. |
| [987 · Graph-based PTQ](batch-046/MxFZ57x7Gl.md) | Adding four routing bits to 1.03 weight bits and 0.004 scale bits gives 5.034 bits per weight over the memory tiers under the stated layout. The timed run uses a different routing width. | Record traffic and quality for the very same packed checkpoint. |
| [1004 · QuaSpa](batch-047/SLBcDQvBbh.md) | One 449 ms step beats 608 ms by 1.35× and 561 ms by 1.25×. The larger ratio compares to sparse BF16 and the smaller to dense FP8. | To isolate fusion, hold precision and sparsity fixed together. Then time a complete image. |
| [1029 · Graph search](batch-048/Z14gV0qz5r.md) | Vectors shrink fourfold. Including links gives threefold. The 4.46× throughput comparison also loses 2.6 recall points. | Tune search width separately to the same recall and charge all links. |
| [1071 · Serving energy](batch-050/m1lq5lg6r1.md) | At two requests per second, 0.0011 Wh per request implies 7.92 W. The paper gives idle power around 120 W. | Reconstruct the concurrency, idle subtraction and measurement interval before extrapolating to daily consumption. |
| [1107 · Edge deployment](batch-052/viySlQiXEA.md) | The reported 9.19 GB exceeds the 8 GB target and exactly sums three model sizes. The sum does not tell us peak use on any one node. | Draw a timeline by node including transfers, live buffers and the final aggregation. |
| [1252 · Maestro](batch-059/3mdCet7vVv.md) | The recovered tables give one Transformer point at 0.18× inference MACs and 0.47× training MACs. Trying all five penalties once costs 3.48 baseline training runs. | State whether a buyer is deploying one model, training it, or finding the operating point. Include the runs that informed the choice. |

## Is the equation doing the work?

| Paper | Observation independent of reviewer identity | Next test |
|---|---|---|
| [982 · NeUQI](batch-046/KraMpsli1q.md) | Across a threshold, subtracting two quadratic expressions at a common symbolic argument is legitimate. The direction of the printed update still appears reversed. | Enumerate a two-weight case and check every interval against direct evaluation. Distinguish errors in exposition from code. |
| [1044 · ASAF](batch-049/erGq3kjCmy.md) | With a 1% budget and upward rounding to 0.5% units, just two strictly positive charges can fit. A claimed 52–57% aggregate sparsity also needs reconciliation with a 15% upper bound per group. | Recover masks and denominators. Compute true joint cost on held-out inputs before crediting the optimizer. |
| [1057 · TailorPiece](batch-050/iUUIk8Nhnj.md) | For the objective S/L², a suffix (1,1) beats (3.5,2). Prepend (0.5,1) to both and 1.5/4 loses to 4/9. A suffix ranking can depend on the prefix. | Check which pairs are feasible. Keep the best sum for each count and compare tiny problems exhaustively. |
| [1060 · Policy quantization](batch-050/jI57OAExtD.md) | Given a fixed state, the penalty in the written equation depends only on a frozen teacher and simulated edits. Its direct gradient on the student is zero, yet the ablation changes agreement by 2.6 points. | Save gradients with and without the term for the same state. Locate any dependence through action selection or state sampling. |
| [1137 · PTNQ](batch-054/AEvu2ifH1r.md) | Once the 16 reconstructed values per channel are fixed, the function that found them need not be evaluated during decoding. | Compare lookup and arithmetic with identical levels, bit packing and numerical checks. A slow decoder need not discredit the level search. |
| [1259 · Ratio penalties](batch-060/Di7xKawV7x.md) | Multiplying a nonzero mask by a common positive scalar leaves its norm ratio unchanged. This removes one way of gaming the penalty. It supplies no conversion to milliseconds. | Hold the projection that creates exact zeros fixed. Change only the cost assigned to a surviving channel. |

## Which result could reverse the decision?

| Paper | Observation independent of reviewer identity | Next test |
|---|---|---|
| [1010 · OAR](batch-047/TtALfYr3Hp.md) | The gap between classification-only and regression-only perturbations falls from 1.30 to 0.10 mAP. Both results improve, ruling out equalization by damaging the better branch in those cells. | Complete the two-by-two comparison with neither and both. Estimate the interaction at each training ablation. |
| [1081 · Spiking LLMs](batch-051/nzkObUsajY.md) | One step reproduces the source perplexity 5.76. Eight steps improve from 319.36 to 12.03 with calibration yet still miss the source badly. | Grade recovery against the source as well as against the damaged model. Price extra steps at matched quality. |
| [1083 · YAQA](batch-051/oGlgHjYKBi.md) | On the three-bit 70B example, divergence falls from 0.138 to 0.094 while accuracy goes from 67.58 to 67.24. | Decide whether preserving the model or improving a task is the goal. Test aligned versus shuffled output directions at fixed spectrum. |
| [1090 · ObjexMT](batch-051/pKKtSi88fH.md) | At full coverage, error 0.397 cannot uniformly beat 0.388. Good selective prediction at smaller coverage remains possible. | Check every claimed dominant curve at its endpoint and compare at matched accepted workloads. Apply this to any confidence-based filter, including this one. |
| [1193 · Drift detection](batch-056/W6fIyuK8Lk.md) | At high class skew the error falls from 2.32 to 0.62 grid steps on one corruption but rises from 1.19 to 1.52 on another. Severity is also conditioned on correct type. | Evaluate the complete decision on unseen mixtures in physical units. Charge false alarms when only the class mix shifts. |
| [1196 · Diffusion QAT](batch-057/XQQMKhGBoY.md) | An evaluation schedule every 100 iterations leaves unexplained how a winning checkpoint at 350 was identified. Selection also uses the test set. | Fix a validation target and common inspection schedule. Time through discovery of the checkpoint, then evaluate independently. |
| [1260 · Variational forecasting](batch-060/EAkjVCtRO2.md) | Ten training seeds leave test-set model selection intact. Absolute error averaged across sampled predictions can reward a point mass at the median. | Select on earlier windows, check distributional quality with a proper score, and report coverage on a fresh window. |

An uncertain review can lead to an unusually good exercise. The question to drop is whether the reviewer's authority makes its conclusion credible. The question to keep is whether another reader can recover the conclusion from the evidence.
