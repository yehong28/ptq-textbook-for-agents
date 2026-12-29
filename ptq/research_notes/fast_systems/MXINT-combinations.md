# MXINT combinations · Post Training Quantization of Large Language Models with Microscaling Formats

[arXiv:2405.07135v3](https://arxiv.org/html/2405.07135v3) · Combination order and Appendix Table 3

**Reported evidence.** For block size 16, MXINT8 activations and MXINT3 weights, Llama-3.1-8B WikiText-2 perplexity is 10.16 with RTN, 7.29 with GPTQ, 8.37 with AWQ and 7.14 with AWQ plus GPTQ. The stated order applies smoothing before GPTQ. At the same width on Llama-2-13B, GPTQ and AWQ plus GPTQ both reach 5.09.

**Control to run.** Reuse identical calibration samples, then reverse the transform order. Charge shared exponents when comparing with integer baselines.

**Scope remaining.** Native hardware timing, order-specific variance and full downstream results.
