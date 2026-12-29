# OneComp · OneComp: One-Line Revolution for Generative AI Model Compression

[arXiv:2603.28845v1](https://arxiv.org/html/2603.28845v1) · Table 3 JointQ versus GPTQ

**Reported evidence.** With identical packed formats, activation ordering and MSE tuning disabled, three-bit group-128 perplexity on Llama-3-8B falls from 45.22 to 9.26. On Qwen3-8B it rises from 11.71 to 12.38 while average zero-shot accuracy improves from 0.654 to 0.668. Both model family and endpoint matter.

**Control to run.** Retest with tuned GPTQ and the same search budget, logging both perplexity and downstream scores.

**Scope remaining.** GPU model for this table, serving time and generality beyond the screened configurations.
