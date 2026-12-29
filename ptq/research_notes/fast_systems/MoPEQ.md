# MoPEQ · MoPEQ: Mixture of Mixed Precision Quantized Experts

[arXiv:2509.02512v1](https://arxiv.org/html/2509.02512v1) · §§5.1–5.3 assignment evaluation

**Reported evidence.** Across four visual MoE models, AutoRound with SignRound uses two-, three- and four-bit candidates. The authors report 63 wins for model-wide allocation versus 42 for per-layer allocation across VLMEvalKit comparisons. DeepSeek-VL2 Small favors model-wide assignment in 22 of 27 comparisons. These comparisons reuse the same models and tasks.

**Control to run.** Constrain both schemes to the same stored bytes per checkpoint and report tied cells, per-task effects and worst expert load.

**Scope remaining.** Device type, throughput and independent verification of each count in Tables 2–5.
