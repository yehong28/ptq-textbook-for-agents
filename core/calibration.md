# Calibration data

Calibration chooses a distribution over update costs. Pooling `Σ XᵢXᵢᵀ / Σ nᵢ` gives each valid token equal weight. Averaging `XᵢXᵢᵀ / nᵢ` gives each sequence equal weight. The two objectives can reverse the winning grid.

**First check.** Split an unchanged token stream into unequal batches. A token-weighted estimate should survive repartitioning when states and masks stay fixed. Then compare independent calibration draws on the same untouched prompts.

**In the code.** [RPTQ](../implementations/traces/RPTQ4LLM.md) can fill only 126 of 128 allocated slots under the mixed loader. Count actual captures. The [five-token example](../implementations/calibration.md) shows why the order of importance scores matters even with the correct count.

## Evidence

- [GPTQ, Alg. 1](https://arxiv.org/abs/2210.17323v2) — For input tokens stored as columns of X, GPTQ starts from the inverse of 2XXᵀ + λI, using an uncentered sum over calibration tokens.
- [Williams & Aletras, §3.6](https://arxiv.org/abs/2311.09755v2) — The study draws ten nonoverlapping calibration sets per source, each containing 128 examples of 2,048 tokens, to measure sampling variation.
- [Self-calibration, §§3.1–3.2](https://arxiv.org/abs/2410.17170v2) — Self-calibration samples the target model starting with only a beginning-of-sequence token, schedules temperature and concatenates short generations to fill the requested length.
- [MaCa, Eq. 2](https://arxiv.org/abs/2602.07465v1) — MaCa averages per-sequence Gram matrices after dividing each by its own sequence length, giving short and long sequences equal weight.
- [CoverCal, Eq. 5 and Proposition 3.2](https://arxiv.org/abs/2604.24008v1) — CoverCal maximizes the total weight of distinct outlier channels covered by a fixed number of samples, counting repeated hits only once.

[Implementation](../details/calibration.md) · [Numerical test](../checks/calibration.py) · [More papers](../papers/calibration.md)

Related · [paired uncertainty estimates](evaluation.md)
