# Quantization Meets dLLMs: A Systematic Study of Post-training Quantization for Diffusion LLMs

[arXiv:2508.14896v3](https://arxiv.org/pdf/2508.14896v3#page=7) · Experimental settings p. 5, Tables 1 and 3, pp. 6–7

**General-task accuracy can hide much larger diffusion-model losses on code.**

On LLaDA-8B, GPTQ W3A16 G128 takes the six-task mean from 65.5 to 63.7. The two math scores average 45.5 to 38.4 and the two coding scores 36.2 to 30.8. At W4A16 on the instruction model, the general average rises from 65.7 to 66.0 while the coding mean falls from 37.6 to 35.2.

**Limit.** The authors use 128 examples from WikiText-2 for most baselines and Pile for AWQ. Math and coding use different generation lengths. The Drop column is relative, whereas subtracting the averages gives percentage points.

**Comparison to run.** Cross the calibration corpus with AWQ and GPTQ. Hold denoising schedule, output length and stopping conditions fixed. Use the per-task baseline instead of relying on a pooled mean, as in the [DLLMQuant audit](../discovery/DLLMQuant.md).

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
