# ABQ-LLM · ABQ-LLM: Arbitrary-Bit Quantized Inference Acceleration for Large Language Models

[arXiv:2408.08554v3](https://arxiv.org/html/2408.08554v3) · Appendix Table 12 LLaMA-13B

**Reported evidence.** The FastTransformer test on A800 40 GB uses 15 input tokens. At 1,024 output tokens, W2A8 ABQ needs 6,885.69 ms and 5.268 GB versus W4A16 CUTLASS at 8,750.98 ms and 8.148 GB. At output 128 the figures are 766.28 versus 999.10 ms. Both weight and activation precision change.

**Control to run.** Repeat at matched quality and longer prompts. Time prefill and autoregressive decoding independently.

**Scope remaining.** Exact batch and memory accounting, comparable quality and reproduction.
