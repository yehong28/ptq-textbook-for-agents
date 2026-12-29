# JARQ — Joint Alternating Refinement for Quantization

Coverage | Paper: pp. 1–33 of 33 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens table columns and loses symbols in some equations, particularly in Appendix G | Reviews: 3/3 | Discussion: all 4 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=9lEvG6Tfku#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=9lEvG6Tfku) · [Chair](https://openreview.net/forum?id=9lEvG6Tfku&noteId=hKcJmQkTJk) · [Accept](https://openreview.net/forum?id=9lEvG6Tfku&noteId=i2WaIg8LFi)

## When can a second pass undo useful work?

A host quantizer has chosen a grid and assigned weights to its permitted values. The paper asks whether refitting the grid to those assignments can unlock better assignments in turn. JARQ refits scales jointly across groups of an output channel, then revisits the integer codes while retaining the original format, groups and zero points. The default loss in Eq. 2 (p. 3) compares the original and compressed weights on the **same inputs from the compressed prefix**, with a penalty for changing weights. The guarantee on pp. 5–6 is local to that calibration problem under exact scale solves.

This distinction matters even within a single model. On Llama-3-8B with three-bit GPTQ, Table 11 (p. 19) favors alternating refinement over scales alone on both corpora. Compared with the host, C4 perplexity improves from 13.242 to 12.011 while WikiText-2 deteriorates from 7.618 to 7.649. Across Table 2 (p. 7), 23 of 24 five-task means improve but only 82 of 120 individual scores do (§4.2, p. 6). The largest gains use uncalibrated RTN, to which refinement also adds calibration data.

## Where the reviews changed the interpretation

- [pFKt](https://openreview.net/forum?id=9lEvG6Tfku&noteId=zLxQ6K0PPo) questioned overlap with GPTQ, the interaction with OmniQuant, absent HQQ and COMQ comparisons, and overfitting beyond three iterations. Pages 2, 5 and 33 already discuss GPTQ’s relation to the code step. Appendix A.1 (p. 13) specifies a clipping-only OmniQuant host followed by refinement. It leaves open whether a fuller host retains the benefit. The [chair](https://openreview.net/forum?id=9lEvG6Tfku&noteId=hKcJmQkTJk) reports a direct HQQ comparison, COMQ discussion and a raised score. The archive lacks the corresponding exchange, so the numerical comparison and any downstream task accuracy sweep beyond the perplexity comparison in Figure 6 (p. 15) cannot be verified here.
- [dMmr](https://openreview.net/forum?id=9lEvG6Tfku&noteId=d6tBrHwRyT) asked about propagated error, fallback regularization and offline cost. The [audit and target comparison](https://openreview.net/forum?id=9lEvG6Tfku&noteId=NROLiqanaj) found 59 fallback calls among 33,128,444 solves with no observed loss increases. Mixing in the full-precision-prefix response at a fixed half weight worsened perplexity in all 24 comparisons. Applying refinement *after* a propagation-aware host helped in all four Table 3a cases (p. 8). These interventions act at different stages. The [efficiency response](https://openreview.net/forum?id=9lEvG6Tfku&noteId=YT9EG1uPeM) offers earlier stopping without timing the saving against the 32-minute 7B RTN run. [dMmr stayed positive](https://openreview.net/forum?id=9lEvG6Tfku&noteId=zXZElCpaex).
- [f4nC](https://openreview.net/forum?id=9lEvG6Tfku&noteId=jyB9RWMQL2) supported the mechanism and asked about task-sensitive weighting and gradient-based code updates. [The authors](https://openreview.net/forum?id=9lEvG6Tfku&noteId=nAJ8HCMiL0) distinguished weighting by input statistics from task importance, identified costs of stronger weighting and acknowledged no direct optimizer comparison. The [follow-up](https://openreview.net/forum?id=9lEvG6Tfku&noteId=06BV85JSks) expressed satisfaction. These were optional extensions.

## Judgment

The [chair recommended acceptance](https://openreview.net/forum?id=9lEvG6Tfku&noteId=hKcJmQkTJk) despite a real limitation. In Appendix D.3 (p. 21), OmniQuant improves local normalized error in 1,794 of 1,904 comparisons but final block output in only two of eight. In one case all seven final-block projections improve locally while block error rises from 0.08358 to 0.10799. When evaluating a plug-in, look first for the host that has already optimized a downstream quantity. Test whether the second pass preserves that accomplishment alongside its own objective.

## What the supplement changes

Table 9 (p. 17) shows a practical alternative. Changing only GPTQ calibration from WikiText-2 to the Pile raises Qwen3-4B GSM8K from 59.67 to 69.98. Refining the original WikiText-2 system reaches 66.19 and loses 1.2 points on MATH-500. Combining the Pile with refinement reaches 72.02 on GSM8K and improves MATH-500 too. Table 14 (p. 27) puts a second choice in perspective. Halving group size increases the Llama-2-7B W3 full build time from 32.13 to 87.96 minutes. Compare the incremental gains of each investment after choosing a sensible calibration corpus.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [pFKt](https://openreview.net/forum?id=9lEvG6Tfku&noteId=zLxQ6K0PPo) | 60 | mixed | Identifies a relevant optimizer interaction but overlooks some discussion of related methods already present in the paper. |
| [dMmr](https://openreview.net/forum?id=9lEvG6Tfku&noteId=d6tBrHwRyT) | 60 | substantive | Asks about the actual use of fallback regularization and propagated error. The authors provide a checkable count. |
| [f4nC](https://openreview.net/forum?id=9lEvG6Tfku&noteId=jyB9RWMQL2) | 50 | mixed | Suggests task weighting and gradient updates, with little evidence about why these alternatives would discriminate the explanation. |

<!-- checked pages=1-33 reviews=all discussion=all -->
