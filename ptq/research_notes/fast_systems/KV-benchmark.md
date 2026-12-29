# KV benchmark · KV Cache Compression, But What Must We Give in Return? A Comprehensive Benchmark of Long Context Capable Approaches

[arXiv:2407.01527v2](https://arxiv.org/html/2407.01527v2) · Experiment hardware and Table 6, 15 LongBench datasets

**Reported evidence.** On Meta-Llama-3-8B-Instruct, the baseline, KIVI two-bit and KIVI four-bit LongBench averages are 45.2, 44.3 and 45.3. Two-bit LCC drops from 57.2 to 50.8 while passage retrieval rises from 67.0 to 67.5. The study uses one or more 80 GB A100 GPUs. Average retention hides code-specific degradation.

**Control to run.** Match residual window and resident bytes. Stratify code and retrieval scores by context length and report latency at equal batch.

**Scope remaining.** Exact device count for each row, runtime costs and paired example outcomes.
