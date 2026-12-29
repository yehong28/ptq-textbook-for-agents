# SalQ-VLM: Fine-Grained Saliency-Guided Quantization for Vision-Language Models

[arXiv:2508.03351v3](https://arxiv.org/pdf/2508.03351v3#page=8) · §3.4.3, pp. 7–8, Table 1, §6.1 and Table 2, pp. 12–13

**Randomly suppressing visual tokens can help one task while harming another.**

In the INT2g128 pilot on Qwen2-VL-7B-Instruct, GPTQ scores 71.93 TextVQA and 74.90 DocVQA. Marking half the vision tokens as low importance at γ=0.01 gives 72.38 and 72.76. Gradient weighting reaches 74.80 and 75.76. The separate INT3 Qwen2-VL-2B panel averages 57.37 versus 56.36 for GPTAQ across eight benchmarks.

**Limit.** The paper describes GPTAQ as the default base with activation ordering and damping 0.01. Table 1 prints GPTQ as reference. A comparison across those rows alone need not isolate weighting. The default calibration uses 512 ShareGPT4V image-caption pairs.

**Comparison to run.** For one backbone and solver, match the total vision-token weight and compare random, gradient-ranked and shuffled gradient weights. Repeat on visual QA and on a document-heavy held-out corpus.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
