# Mixed precision and sparse exceptions

Choose upgrades by marginal gain under a shared budget. A weight’s error may cancel a neighbor’s. Removing that error can increase total loss. A gain measured with other weights frozen can change after compensation or a second upgrade.

**First check.** Price the **increment** in encoded bytes, including indices, scales and padding. Evaluate the chosen combination jointly. If the decision depends on a small margin, test a swap with the best excluded candidate after identical refitting.

**In the code.** Replaying the same bit assignment can change the calibration matrix in [SliM-LLM](../implementations/traces/SliM-LLM.md). Compare the dead mask, diagonal and grid parameters before attributing a loss difference to the allocation.

## Evidence

- [OWQ, Eq. 6 and following discussion, PDF p. 4](https://arxiv.org/abs/2306.02272v4) — OWQ ranks columns by diagonal curvature times squared column quantization error and retains selected columns in high precision after compensation.
- [SpQR, Alg. 1, outliers and fit_statistics](https://arxiv.org/abs/2306.03078v1) — SpQR estimates the benefit of excluding individual weights from a group, masks selected outliers when fitting statistics and quantizes those statistics too.
- [SqueezeLLM, Eqs. 5–6 and §4.2](https://arxiv.org/abs/2306.07629v4) — SqueezeLLM weights scalar clustering by diagonal Fisher estimates and stores selected outliers and sensitive weights separately.
- [HAWQ-V2, §2.3, Eq. 2.11 and following paragraph](https://arxiv.org/abs/1911.03852v1) — For a target model size, HAWQ-V2 selects the admissible precision assignment minimizing the sum of each layer’s squared quantization error weighted by its mean Hessian eigenvalue.
- [Q-Palette, §2.1, Eq. 1](https://arxiv.org/abs/2509.20214v2) — Q-Palette formulates one quantizer choice per layer as multiple-choice knapsack using an additive sensitivity-weighted error surrogate under a total bit budget.

[Implementation](../details/mixed-precision.md) · [Numerical test](../checks/mixed_precision.py) · [More papers](../papers/mixed-precision.md)

Related · [routed upgrades](experts.md)
