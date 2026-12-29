# ProQuant · ProQuant: Preserving Expert Quality over Quantity in Ultra-Low-Bit Quantization of Mixture-of-Experts Models

[arXiv:2610.30779v1](https://arxiv.org/html/2610.30779v1) · Implementation setup and Tables 3–4

**Reported evidence.** Two A800s run the reported experiments. At 1.5 average expert bits on Qwen3-30B-A3B-Instruct-2507 the six-task means are 67.30 with ProQuant, 64.77 without RoCo and 65.91 for direct RMSNorm tuning. GSM8K alone slightly favors omitting RoCo, 94.16 versus 93.93. At 2.0 bits, adding zero as a candidate lowers the Table 3 mean from 68.46 to 66.98 for the {1,2,3} comparison.

**Control to run.** Equalize tuning steps and total bytes, counting non-expert tensors. Track per-task changes and experts removed.

**Scope remaining.** Deployment speed, mixed-kernel coverage, tuning cost and repeat variance.
