# I-LLM · I-LLM: Efficient Integer-Only Inference for Fully-Quantized Low-Bit Large Language Models

[arXiv:2405.17849v2](https://arxiv.org/html/2405.17849v2) · Implementation details and §4.2 Table 4

**Reported evidence.** The A6000 experiments keep nonlinear activations at eight bits and use 128 reconstruction samples. LLaMA-7B W4A4 WikiText-2 perplexity goes from 9.44 with FSBR to 9.12 after the integer SwiGLU step and 9.52 after normalization. The comparison starts with simulated quantization. Its metric is perplexity.

**Control to run.** Measure every incremental replacement in a real integer backend. Report conversion time alongside perplexity.

**Scope remaining.** Deployment latency, energy and exact correspondence of simulated and executable operators.
