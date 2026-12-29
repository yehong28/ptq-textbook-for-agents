# QUICK · QUICK: Quantization-aware Interleaving and Conflict-free Kernel for efficient LLM inference

[arXiv:2402.10076v1](https://arxiv.org/html/2402.10076v1) · §4.3 Table 1 and limitations

**Reported evidence.** On an A6000 with an i9-13900K and 128 GB RAM, the vLLM benchmark gives Vicuna-13B 985.2, 1,030.4 and 1,308.6 tokens/s with FP16, AWQ and QUICK. For Llama-2-70B, AWQ reaches 224.3 and QUICK 290.2. FP16 runs out of memory, so the 29% improvement uses AWQ as denominator. The paper flags efficiency at batches above 512.

**Control to run.** Use the same AWQ checkpoint and vLLM version, varying only the kernel and effective batch. Include decode-only time alongside throughput.

**Scope remaining.** Exact request distribution, peak memory and independent replication.
