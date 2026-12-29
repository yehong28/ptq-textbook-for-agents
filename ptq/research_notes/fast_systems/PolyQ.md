# PolyQ · PolyQ: Codesigning End-to-End Quantization Framework for Scalable Edge CPU LLM Inference

[arXiv:2607.14618v1](https://arxiv.org/html/2607.14618v1) · §5.1 CPU setup and Tables 2–3

**Reported evidence.** For Llama-2-13B, moving the target from 2.5 to 2.6 bits lowers perplexity from 44.78 to 5.96. At three bits the RAPL measurements give 6.10 versus 6.03 J/token on Ryzen 9 9950X and 2.41 versus 2.37 on Intel N250 for PolyQ versus AWQ plus T-MAC. The energy comparison uses a different operating point from the quality transition.

**Control to run.** Sweep around 2.6 bits using the same inputs, recording actual packed bytes and joules per correct answer.

**Scope remaining.** Sensitivity to calibration seeds, energy sampling domain and direct low-budget energy data.
