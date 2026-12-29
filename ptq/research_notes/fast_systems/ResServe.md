# ResServe · ResServe: Accurate and Efficient FP4 LLM Inference with Residue Compensation

[arXiv:2611.08713v1](https://arxiv.org/html/2611.08713v1) · Appendix C.5 HTTP protocol and Table 9

**Reported evidence.** For Qwen3-8B on one SM100 GPU, NVFP4 W4A4 takes 840.48 ms end to end. ResServe takes 868.76 ms at selective prefill ratio zero and 881.35 ms at 0.25. Time to first token rises from 90.90 to 100.82 ms over the same baseline-to-0.25 comparison. Requests use 8,192 inputs and 256 outputs, one request/s, with 32 warmups and 128 measured per process across three processes.

**Control to run.** Hold the arrival trace fixed, sweep prefill ratio and report task score against tail latency.

**Scope remaining.** Process-level variance, saturation behavior and measured p99 latency.
