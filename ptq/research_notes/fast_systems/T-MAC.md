# T-MAC · T-MAC: CPU Renaissance via Table Lookup for Low-Bit LLM Deployment on Edge

[arXiv:2407.00088v2](https://arxiv.org/html/2407.00088v2) · Tables 5 and 7 discussion

**Reported evidence.** For two-bit Llama-2-7B on Jetson AGX Orin, T-MAC on CPU produces 15.62 tokens/s at 10.4 W, versus llama.cpp CPU at 7.08 and 15.0 W and GPU at 20.03 and 30.8 W. Table 5 reports 0.66, 2.12 and 1.54 J/token respectively. The GPU still wins on throughput. Table 7 marks two-bit NPU figures as projections.

**Control to run.** Hold thermal conditions and token counts fixed. Measure wall energy per token and time to first token separately from GEMV throughput.

**Scope remaining.** Sensor boundaries, thermal steady state and direct two-bit NPU measurements.
