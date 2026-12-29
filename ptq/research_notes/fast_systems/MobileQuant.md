# MobileQuant · MobileQuant: Mobile-friendly Quantization for On-device Language Models

[arXiv:2408.13933v2](https://arxiv.org/html/2408.13933v2) · On-device setup and Appendix A.2 Table 8

**Reported evidence.** The device setup identifies a Galaxy S24 with Snapdragon 8 Gen 3 HTP. For Gemma-2B the MobileQuant W8A8 and W4A8 rows take 752 and 460 ms to encode 256 tokens. The generation entries at context 1,024 are 60 and 40 ms. The separate full W4A8 row gives 98 and 40 ms, so prompt sensitivity differs sharply.

**Control to run.** Fix the graph and operator coverage before changing weight width. Compare sustained energy and accuracy.

**Scope remaining.** Thermal effects, paired quality for those latency rows and backend replication.
