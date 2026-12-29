# MARLIN · MARLIN: Mixed-Precision Auto-Regressive Parallel Inference on Large Language Models

[arXiv:2408.11743v1](https://arxiv.org/html/2408.11743v1) · Tables 1–2 and Figs. 14–15 discussion

**Reported evidence.** Against vLLM FP16, MARLIN generates 2.93× faster at batch 1 and 1.20× at 128 for Llama-2-7B on one A10. For Llama-2-70B at batch 1 the speedup drops from 2.55× on two A100s to 1.38× on eight. The separate A6000 server simulation measures time per output token. The sparse accuracy row also uses distillation.

**Control to run.** Fix GPU count, sequence lengths and weight quality. Compare generation time and prefill independently at batches 1, 16 and 128.

**Scope remaining.** No matched sparse retraining control, raw latency traces or execution.
