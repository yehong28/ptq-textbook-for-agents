# ELUTQ · ELUTQ: Optimizing Quantization Accuracy under LUT-Based Computation for Edge LLMs

[arXiv:2510.19482v4](https://arxiv.org/html/2510.19482v4) · Appendix H.2 Table 15

**Reported evidence.** For 1,024-token generation with Llama-3.1-8B, the two-bit BCQ row reaches 256 tokens/s on A100 and 311 on H100, against AWQ at 175 and 217. The authors convert HLQ weights to BCQ and run AnyBCQ. The RTX 4090 row gives 210 versus 138. These are GPU backend results for converted weights.

**Control to run.** Compare converted and original weights at equal quality and count any conversion buffers. Separate preprocessing from decode.

**Scope remaining.** Edge CPU extrapolation, batch-specific latency and quality after conversion.
