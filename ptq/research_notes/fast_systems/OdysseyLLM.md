# OdysseyLLM · A Speed Odyssey for Deployable Quantization of LLMs

[arXiv:2311.09550v1](https://arxiv.org/html/2311.09550v1) · Inference setup and Appendix A.3 Table 7

**Reported evidence.** The paper identifies A100 80 GB GPUs for latency measurements. At batch four on Llama-2-13B, Hugging Face FP16 takes 5,610 ms, its bitsandbytes four-bit path 19,435 ms, and the authors’ W4A8 pipeline 1,447 ms. The paper reports 13.42× relative to the slower four-bit implementation and 3.87× against FP16. Dividing the rounded displayed times gives about 13.43× and 3.88×.

**Control to run.** Use the same optimized inference engine with identical generation settings, changing only precision and the required GEMM path.

**Scope remaining.** Software version sensitivity, quality at equal latency and direct kernel attribution.
