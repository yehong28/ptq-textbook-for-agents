# Saliency-Aware Regularized Quantization Calibration for Large Language Models

[arXiv:2605.05693v2](https://arxiv.org/pdf/2605.05693v2#page=8) · §3.2, p. 6 and §§4.1–4.2, pp. 7–8, Table 1

**Compare saliency with identity weighting before assigning all improvement to regularization.**

The fixed calibration set contains 128 WikiText-2 training samples. On LLaMA2-7B with dense G128 at W3A16, WikiText-2 perplexities are 6.80 for GPTQ, 6.65 for GPTAQ, 7.49 for SARQC-GBS with identity weights and 6.63 with saliency. Thus saliency gains 0.86 over identity here but only 0.02 over GPTAQ. On LLaMA2-13B identity gives 6.36 and saliency 6.40.

**Limit.** Same-source perplexity does not test domain transfer. MoE runs use G64 and omit GPTAQ. The saliency variant can lose to identity.

**Comparison to run.** Cross the identity and saliency penalty with a damping sweep on the same grid. Keep WikiText calibration fixed and evaluate C4 and QA in addition to WikiText. Check [DRQ](../discovery/DRQ.md) as an independent shift treatment.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
