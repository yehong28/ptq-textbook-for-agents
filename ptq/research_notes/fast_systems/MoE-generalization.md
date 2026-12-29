# MoE generalization · Efficient Quantization of Mixture-of-Experts with Theoretical Generalization Guarantees

[arXiv:2604.06515v1](https://arxiv.org/html/2604.06515v1) · §§5.2–5.3 and Table 2

**Reported evidence.** On GPTQ-quantized Mixtral 8×7B, non-expert parameters use three bits. At 2.5 average expert bits, the eight-task accuracy of router-norm ranking changes from 67.01% with {2,3} to 49.78% with {1,2,3}. Adding MaxVar reordering gives 67.17% and 68.38%. Whether one-bit experts are permitted changes the value of the correction.

**Control to run.** Hold the actual numbers of experts in each precision fixed and randomize only which high-variance experts are protected.

**Scope remaining.** Mixtral evaluation device, actual packed overhead, theorem assumptions and unseen routing loads.
