# Beyond 4 bits: Data-Centric Post-training Quantization and Recovery

[arXiv:2610.28537v2](https://arxiv.org/pdf/2610.28537v2#page=9) · §§4.4–4.5, Tables 6–7, pp. 8–10

**Reasoning calibration trades QA for stronger generation at two bits.**

On Llama-3.1-8B, switching 2-bit YAQA calibration from web to reasoning takes QA from 65.1 to 62.1 and generation from 9.6 to 26.6. The calculated changes are −3.0 and +17.0 points. On Phi-4-mini, long codebook-only recovery on the reasoning base takes GSM8K from 54.1 to 62.5 and HumanEval from 20.7 to 36.6, while IFEval falls from 32.2 to 27.7.

**Limit.** Table 6 gives representative mixtures. Its full-sweep ranges include recipes omitted from the displayed subset. Table 7 adds optimization. The short-budget recovery crossover tests one domain pair.

**Comparison to run.** Cross web and math independently at calibration and recovery. Preserve all untuned checkpoints, fix optimization tokens and compare the same QA, generation and instruction endpoints. Include the [PV-Tuning baseline](../calibration_followup/PV-Tuning.md).

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
