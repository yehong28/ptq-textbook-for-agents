# 4. KV-cache quantization

Status: DRAFT IN PROGRESS

## Planned outline

1. Motivation: why the KV cache is a separate quantization target
2. Notation and the basic quantizer
3. Grouping: per-channel vs per-token
4. Streaming and residual full-precision windows
5. Non-uniform and sensitivity-weighted quantizers
6. Outlier, pivot and sink tokens
7. Coupled and vector codebooks
8. Memory and context-length results
9. Interaction with weight and activation quantization
10. Disagreements and non-comparable settings
11. Practical takeaways
12. Gaps flagged for later readers
13. Sources used
