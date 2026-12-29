# QuantMoE-Bench · QuantMoE-Bench: Examining Post-Training Quantization for Mixture-of-Experts

[arXiv:2406.08155v2](https://arxiv.org/html/2406.08155v2) · Experimental setup and Table 8 frequency/outlier ablation

**Reported evidence.** On DeepSeek-MoE-16B-base at 2.97 bits, the six-task mean moves from 64.66% at α=0 to 65.21% at 0.1 and 64.12% at 1. The study uses eight H100s. The text defines α as a frequency-based share but describes 0.1 as 20% of four-bit expert weights, so the denominator needs verification.

**Control to run.** Log selected four-bit expert weights by heuristic, their intersection and total bytes. Tune α on a separate validation panel.

**Scope remaining.** Exact α normalization, realized mixed rates, confidence intervals and serving performance.
