# FluxBin · FluxBin: Flexible LUT-based Ultra-low-bit LLM Inference by Algorithm-Kernel Synergy

[arXiv:2608.15602v1](https://arxiv.org/html/2608.15602v1) · Table 8 energy protocol and Table 12 GEMV

**Reported evidence.** On A100, batch one, 128 input and 128 output tokens, power sampling every 100 ms excludes ten seconds of warmup. Llama-2-7B FP16 consumes 3,467.69 J versus 462.98 J for 2b-g128 and 401.16 J for 4b-g128. The lower precision uses less average power but more energy than four bits. The isolated 4,096-square GEMV takes 41 versus 56 µs for those two formats.

**Control to run.** Measure identical output counts with synchronized start and stop boundaries. Separate kernel latency from total decode duration and compare quality.

**Scope remaining.** Per-request denominator of total energy, idle subtraction, timing variability and complete task tradeoff.
