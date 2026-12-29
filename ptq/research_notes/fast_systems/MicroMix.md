# MicroMix · MicroMix: Efficient Mixed-Precision Quantization with Microscaling Formats for Large Language Models

[arXiv:2508.02343v2](https://arxiv.org/html/2508.02343v2) · §4.4 Fig. 6 discussion and Table 9

**Reported evidence.** The RTX 5090 single-kernel study reports 2.29–3.38× over TensorRT FP16 and up to 1.74× over FP8. Offline reordering and quantization in Table 9 take 179 s for Llama-3.1-8B at 5.51 average bits and 406 s for Qwen2.5-32B at 5.22. Respective weight memory is 5.09 and 24.54 GB. Hardware attribution of that offline table is unresolved.

**Control to run.** Hold average stored bytes and channel mixture constant. Include reordering and activation quantization when timing complete requests.

**Scope remaining.** Offline hardware, allocation breakdown and steady-state serving performance.
