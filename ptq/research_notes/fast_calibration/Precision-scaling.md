# Scaling Laws for Precision

[arXiv:2411.04330v2](https://arxiv.org/pdf/2411.04330v2#page=5) · §§2.3–3.1, pp. 4–6, Figure 2 and Eq. 2, p. 5, Figure 7 discussion, p. 11, Table 2, p. 32

**The data axis of this PTQ scaling law is pretraining exposure.**

The Figure 2 caption reports R² 0.97 for fitted PTQ degradation. The Eq. 2 term scales as D raised to 0.5068 divided by N raised to 0.3439 at fixed post-training precision, using Table 2. Thus doubling pretraining tokens at fixed parameter count multiplies this fitted penalty by about 1.42. Total post-quantization loss can still fall if the baseline improves sufficiently. The broader fit reports R² 0.90 over more than 1,000 observations from 465 pretraining runs.

**Limit.** Several observations share a training run. The fit cannot predict the effect of doubling the number of PTQ calibration tokens.

**Comparison to run.** Cross checkpoints from one training trajectory with repeated calibration draws. Plot baseline loss and excess quantized loss separately, and hold out complete trajectories for any transfer claim.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
