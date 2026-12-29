# IMC-CLINIC: Coupled Loss-Informed Newton Iterations for Clipping in Analog In-Memory Computing
Coverage | Paper: archived extracted text pp. 1–45 of 45 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 8 author responses, 1 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=qKZewFbAXh) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=qKZewFbAXh&noteId=ErixuJYtUW)

## What analog accumulation changes

An analog array accumulates products before digitizing each row tile. The converter’s full-scale range grows with tile height, while the typical partial sum can grow only as its square root [§2.1, p. 3](https://openreview.net/pdf?id=qKZewFbAXh#page=3). The same converter error becomes a different error in the final output when quantization scales change. This gives an incentive to accept *more* operand clipping than digital reconstruction would. The authors target high signal-to-noise, switched-capacitor SRAM emulation. Their setup rotates weights and activations, uses W8A8 via four 4-bit slice products, a 9-bit converter per partial sum, and 512-row tiles [Appendix E, pp. 31–33](https://openreview.net/pdf?id=qKZewFbAXh#page=31).

[Equation 9](https://openreview.net/pdf?id=qKZewFbAXh#page=5) adds three contributions. Two leading per-coordinate signal–error terms approximate the diagonal. Signed clipping means accumulate and interact even when centered errors are weakly correlated. The ADC contribution scales with tile count and the squared product of activation and weight scales. The empirical checks matter. A representative query projection retains 95.5% of the six-term second moment with just two terms, yet omitting the accumulated bias underestimates operand MSE by roughly 45–50% on queries and keys [pp. 21–24](https://openreview.net/pdf?id=qKZewFbAXh#page=21). Three clipping fractions govern positive and negative activation range and weight range. Shared inputs tie the first two across projections. The [solver, pp. 29–30](https://openreview.net/pdf?id=qKZewFbAXh#page=29) starts from a 16-candidate bank, omits density-sensitive Hessian terms and tests the actual projected step for descent, sufficient decrease and positive approximate curvature.

## Four claims with different evidence

1. **ADC awareness matters.** On Llama-3.2-3B, removing the ADC term increases perplexity from 12.27 to 127.91. Independent operand optimization gives 15.80 and removing signed bias gives 12.76 [Table 11](https://openreview.net/pdf?id=qKZewFbAXh#page=41).
2. **Second-order updates accelerate this surrogate.** At identical initialization, Newton reaches the 95% improvement threshold on 112/112 cases in median 72 ms. Projected descent reaches 87/112 in 30 seconds, with median 1.10 seconds among successes [Appendix E.7](https://openreview.net/pdf?id=qKZewFbAXh#page=34).
3. **Numerical near-optimality applies to the calibration objective.** Branch and bound tests whether any point saves over 1% of the candidate’s loss [Eq. 14](https://openreview.net/pdf?id=qKZewFbAXh#page=42). All 196 and 252 projections on two models pass, at median 16.88 and 18.58 minutes per projection for separate offline validation [Table 14](https://openreview.net/pdf?id=qKZewFbAXh#page=45).
4. **Surrogate fidelity is local evidence.** The median 2–4% mismatch with measured output MSE is evaluated at selected factors for one model [Appendix E.6](https://openreview.net/pdf?id=qKZewFbAXh#page=33). It gives no uniform ranking guarantee. On that model digital W8A8 gets 7.82 perplexity, close to FP16’s 7.81 [Table 3](https://openreview.net/pdf?id=qKZewFbAXh#page=35).

## Review and resolution

[iah6](https://openreview.net/forum?id=qKZewFbAXh&noteId=jSSc1WA1MD) required a matched empirical optimizer and credible circuit nonidealities. Originally the main grid had a digital weight step and ADC-enabled block activation step. Only a separate coarse alternating search directly evaluated both through the converter. The [common response](https://openreview.net/forum?id=qKZewFbAXh&noteId=pn8zgQN9dN) points to a revised appendix absent from this extraction. The [detailed reply](https://openreview.net/forum?id=qKZewFbAXh&noteId=I4N8rvR1Yz) expands direct search to all four models. IMC-CLINIC wins downstream accuracy on three, losing by 0.23 points on Llama-3.1-8B to the finer grid. Geometric mean speedups are 4.90× and 8.50× over 11- and 21-point grids. See also the authors’ [circuit references](https://openreview.net/forum?id=qKZewFbAXh&noteId=q3UBfVvmXU). The reviewer [accepted the optimizer comparison and pressed for settings](https://openreview.net/forum?id=qKZewFbAXh&noteId=NImE0Dboey). The [last quantitative answer](https://openreview.net/forum?id=qKZewFbAXh&noteId=brfMIWeWYy) explicitly freezes nominal calibration for eight simulated perturbations. At half-LSB peak ADC nonlinearity perplexity changes from 12.27 to 23.63 versus 19.12 to 332.15 for the original grid. The [general follow-up](https://openreview.net/forum?id=qKZewFbAXh&noteId=pwB1Z4ehkb) adds no measurement.

[QYEH](https://openreview.net/forum?id=qKZewFbAXh&noteId=5RV6eTav6X) questioned how much accuracy remains attainable beyond the surrogate optimum. The [reply](https://openreview.net/forum?id=qKZewFbAXh&noteId=eBE8B34MKk) emphasizes tractability and empirical Fisher weighting. [Table 13](https://openreview.net/pdf?id=qKZewFbAXh#page=42) actually shows a meaningful metric disagreement. Perplexity improves to 11.88 but mean task accuracy falls from 57.5% to 56.8%. One reweighting cannot bound the remaining headroom.

[mFZC](https://openreview.net/forum?id=qKZewFbAXh&noteId=wz6tOeCt7H) observes that an unclipped 10-bit ADC already beats calibrated 9-bit perplexity, 10.25 versus 12.27 [Table 4](https://openreview.net/pdf?id=qKZewFbAXh#page=37). The [first answer](https://openreview.net/forum?id=qKZewFbAXh&noteId=7BAY6HZNsw) describes modeled energy over 8–12 bits, fixed shared ADC-range clipping benefiting all methods, and worse perplexity with propagated quantized inputs, 12.66 versus 12.27. The [second](https://openreview.net/forum?id=qKZewFbAXh&noteId=072VgMpW5U) calls Hadamard rotation essential and excludes loading and offline rotation from calibration timing. Direct comparisons to each requested range controller and measured end-to-end energy remain open. The cited 24.9× ratio is a normalized macro comparison [pp. 17–18](https://openreview.net/pdf?id=qKZewFbAXh#page=17).

## Textbook verdict

The [chair](https://openreview.net/forum?id=qKZewFbAXh&noteId=tCGdXPuVR3) accepted the stronger baseline and remained unconvinced about reliability across devices. Preserve the late robustness results. They test *deployed performance of fixed settings*, whereas the missing test asks whether the surrogate still ranks candidate settings correctly. Measure its predicted and empirical errors on the same threshold grid under each perturbation, then compare fixed and recalibrated regret against direct hardware-aware search. This would distinguish an accurate error model from a fortunate robust operating point.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [iah6](https://openreview.net/forum?id=qKZewFbAXh&noteId=jSSc1WA1MD) | 70 | substantive | Demands an empirical optimizer on the same grid and revisits the scope of the simulated nonidealities. |
| [QYEH](https://openreview.net/forum?id=qKZewFbAXh&noteId=5RV6eTav6X) | 60 | substantive | Separates tractability from distance to the attainable accuracy. No independent optimization result. |
| [mFZC](https://openreview.net/forum?id=qKZewFbAXh&noteId=wz6tOeCt7H) | 70 | substantive | Compares calibrated nine-bit performance with the unclipped ten-bit alternative and asks what energy is saved. |

<!-- checked pages=1-45 reviews=all discussion=all -->
