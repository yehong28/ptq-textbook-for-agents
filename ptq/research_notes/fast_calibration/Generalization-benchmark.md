# Evaluating the Generalization Ability of Quantized LLMs: Benchmark, Analysis, and Toolbox

[arXiv:2406.12928v1](https://arxiv.org/pdf/2406.12928v1#page=6) · Table 1, p. 3, BOSS protocol p. 4 and Table 3, p. 6

**Changing the number of shots can reverse the preferred calibration dataset.**

For Baichuan2-7B GPTQ W3A16 evaluated on C-EVAL humanities, Table 3 gives zero-shot 30.0 after C-EVAL humanities calibration and 28.0 after CMMLU humanities. At five shots it gives 38.1 and 41.9. The calculated advantage of in-source calibration moves from +2.0 to −3.8 points.

**Limit.** The English BOSS protocol on p. 4 separately describes sampling 300 items from each out-of-distribution test set for calibration. Verify whether these IDs are removed before scoring. That risk should not be transferred to the Chinese example without evidence.

**Comparison to run.** Freeze calibration and held-out IDs before running [an overlap audit](../../research_opportunities/overlap/README.md). Draw identical demonstrations for both calibrated copies, repeat over demonstration seeds and evaluate both shot counts.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
