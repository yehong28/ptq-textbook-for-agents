# LLMC · LLMC: Benchmarking Large Language Model Quantization with a Versatile Compression Toolkit

[arXiv:2405.06001v3](https://arxiv.org/html/2405.06001v3) · Appendix A.6 and Figs. 6–9 discussion

**Reported evidence.** The TensorRT-LLM study contrasts A100 80 GB with Drive Orin. At 32,000 input and 512 output tokens, the authors report 20–30% faster prefill and 40–60% faster decoding with W8A8. Group-128 four-bit weight-only slows prefill by about 10% while speeding decode by 40–60%. Drive Orin also benefits in prefill.

**Control to run.** Profile the same model and batch at 1K and 32K inputs on both devices. Report first-token and decode latency separately.

**Scope remaining.** Individual figure points, per-device batch constraints and calibration-to-serving equivalence.
