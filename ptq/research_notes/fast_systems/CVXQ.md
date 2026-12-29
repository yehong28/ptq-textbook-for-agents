# CVXQ · Foundations of Large Language Model Compression -- Part 1: Weight Quantization

[arXiv:2409.02026v2](https://arxiv.org/pdf/2409.02026v2) · PDF p. 9, 2.x-bit Llama-2 discussion and Table 3b

**Reported evidence.** On A100, quantization of Llama-2-7B at 64 CVXQ iterations takes 47 min against 18 min for the OWQ/GPTQ comparator, excluding validation. The separate OPT-13B three-bit table reports 13.71% quantization overhead at cluster size 64, falling to 3.44% at 256. Timing and storage refer to different model families.

**Control to run.** Match serialized bytes rather than nominal bits, then measure calibration and validation separately on the same model.

**Scope remaining.** Actual packed kernel cost, timing variance and all validation compute.
