# 5. Serving performance

**Status: DRAFT IN PROGRESS**

## Planned outline

1. Motivation: why accuracy-per-bit is not the serving metric
2. A cost model for quantized inference (notation)
3. Weight-only quantization: memory footprint and memory-bound decoding
4. Weight-activation quantization: integer kernels, mixed-precision overheads
5. Rotation-based methods: online transform overhead
6. Vector/codebook and sparse-outlier formats: dequantization cost
7. KV-cache quantization: memory and throughput
8. Number formats (BF16/FP) and kernel support
9. Quantization wall-clock cost
10. Disagreements and non-comparable settings
11. Practical takeaways
- Gaps flagged for later readers
- Sources used
