# VecInfer · VecInfer: Efficient LLM Inference with Low-Bit KV Cache via Outlier-Suppressed Vector Quantization

[arXiv:2510.06175v1](https://arxiv.org/html/2510.06175v1) · Fig. 6 discussion and Table 5 codebook ablation

**Reported evidence.** Large-batch self-attention on an H100 80 GB reports 2.6–3.3× over vanilla full attention. At nominal two bits on Llama-3.1-8B-Instruct, d8b16 and d4b8 average 52.8 and 52.7. The latter codebook takes 2,048 bytes versus 1,048,576 by the stated FP16 formula. Those are per-book sizes.

**Control to run.** Compare end-to-end decode at equal resident cache bytes, holding batch and context fixed. Count how many codebooks are actually duplicated.

**Scope remaining.** Peak resident memory, kernel scheduling traces and full-model speedup.
