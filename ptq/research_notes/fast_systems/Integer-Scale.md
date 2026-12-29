# Integer Scale · Integer Scale: A Free Lunch for Faster Fine-grained Quantization of LLMs

[arXiv:2405.14597v2](https://arxiv.org/html/2405.14597v2) · Inference framework and §§5.4–5.5, Fig. 5

**Reported evidence.** The W4A8 kernel test has K=4,096 and N=22,016. For Mixtral 8×7B, the four-A100 end-to-end run reaches at most 1.55× FP16 and 1.3× W4A16. The authors supply the W4A16 Mixtral implementation themselves because their Marlin version lacks support.

**Control to run.** Hold routing, activation width and backend fixed. Swap float versus integer scales and time expert GEMM and communication separately.

**Scope remaining.** Batch-specific speedups, precision-matched expert kernel baseline and execution.
