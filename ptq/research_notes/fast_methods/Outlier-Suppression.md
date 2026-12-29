# Outlier Suppression · v3

[arXiv:2209.13325 v3](https://arxiv.org/pdf/2209.13325v3#page=8) · §§3–4 selections and Table 3

**Mechanism.** Move LayerNorm gain into downstream branches and select clipping bounds with token ranges. The gain transformation can reduce activation extremes before the clipping search.

**Reported result.** RoBERTa six-bit PTQ on CoLA. MinMax and MinMax plus migration each give 0.0 on the reported Matthews scale. Token-wise clipping gives 37.64, the combination 46.35 and FP32 62.50. This is an encoder task.

**Test to run.** Use a factorial comparison with equal calibration budgets before transferring the conclusion to decoder-only models. Migration alone did not recover this particular score.

**Unchecked.** Transfer to RMSNorm decoders, entire benchmark suite and independent execution.
