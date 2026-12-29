# Activation outliers

A shared step set by one large activation can erase small values on other channels. For `x′=D⁻¹x` and `W′=WD`, the dense product is unchanged. Reducing activation range can increase the range of each weight group that contains a rescaled column.

**First check.** Hold the tokens fixed. Measure output error with only W rounded, only X rounded, then both. If a smoother helps only the second run, inspect the weight groups before increasing its strength.

**In the code.** The [SmoothQuant path](../implementations/traces/smoothquant.md) measures channel peaks and operator scales in separate passes. Keep both sets of statistics tied to their checkpoint. Check the [activation controls](../implementations/calibration.md) before changing the clipping rule.

## Evidence

- [ZeroQuant, §4.1](https://arxiv.org/abs/2206.01861v1) — ZeroQuant computes activation ranges dynamically per token and shares weight quantization parameters within groups.
- [LLM.int8(), §3.2, Eq. 8](https://arxiv.org/abs/2208.07339v2) — LLM.int8() separates features with at least one activation above a magnitude threshold, adding their FP16 products to the rescaled INT8 result for the remaining features.
- [SmoothQuant, Eq. 4, Fig. 5](https://arxiv.org/abs/2211.10438v7) — SmoothQuant divides activations and multiplies matching weights by the same channel factor s = activation_peak^α / weight_peak^(1−α).
- [Outlier Suppression+, Eq. 1, Fig. 2](https://arxiv.org/abs/2304.09145v3) — Outlier Suppression+ shifts channels individually to align asymmetric activation ranges before scaling concentrated outliers.

[Implementation](../details/activations.md) · [Numerical test](../checks/activations.py) · [More papers](../papers/activations.md)

Related · [mixing channels across a basis](rotations.md)
