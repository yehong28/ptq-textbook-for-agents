# DualQuant · DualQuant: Dual-scale Calibration-free Weight-and-Activation Quantization for LLMs

[arXiv:2610.13767v1](https://arxiv.org/html/2610.13767v1) · Packed accuracy check and Table 11 GPU breakdown

**Reported evidence.** On RTX 4090 with Llama-3.1-8B, group-64 INT4 W4A4 lowers batch-16 prefill GPU time from 145.71 to 59.64 ms and decode from 23.33 to 16.88 ms. Activation quantization contributes 3.09 and 0.72 ms. The BF16 language-model head remains. Packed WikiText-2 perplexity is 6.74 versus 6.73 in simulation.

**Control to run.** Compare wall time with component sums under a fixed batch and context. Toggle activation quantization only where a compatible baseline exists.

**Scope remaining.** End-user latency, cross-device transfer and variance of the 0.01 perplexity difference.
