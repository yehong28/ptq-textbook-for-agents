# XFP · XFP: Quality-Targeted Adaptive Codebook Quantization with Sparse Outlier Separation for LLM Inference

[arXiv:2605.14844v1](https://arxiv.org/html/2605.14844v1) · Tables 6–7 on DGX Spark and RTX PRO 6000, Table 17 sampling

**Reported evidence.** On RTX PRO 6000 Blackwell with Qwen3.5-122B-A10B, the one-GPU comparison at 1,500 output tokens gives XFP 110 versus Marlin INT4 73.6 tokens/s, about 49% faster. GSM8K strict-match over three seeds is 94.62% versus 95.27%. The 138 tokens/s figure uses two GPUs. The 50-question DGX Spark probe is a distinct benchmark.

**Control to run.** Hold tensor parallelism, calibration, length and scoring fixed. Vary Lloyd initialization independently of expert sampling.

**Scope remaining.** Tail latency, simultaneous users and codebook variability across full replications.
