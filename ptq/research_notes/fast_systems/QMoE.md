# QMoE · QMoE: Practical Sub-1-Bit Compression of Trillion-Parameter Models

[arXiv:2310.16795v1](https://arxiv.org/html/2310.16795v1) · Tables 7–8 and Fig. 5 runtime discussion

**Reported evidence.** Switch c2048 falls from 3,142 GB to 158.6 GB including dense layers. A single A6000 takes 13.3, 16.0 and 20.8 hours at the three calibration budgets. Compressed inference uses four A6000s or eight 3090s. The uncompressed runtime is estimated by aliasing expert weights, which removes storage pressure.

**Control to run.** Validate the aliasing approximation on a smaller model that fits both ways. Break out routing, memory traffic and expert compute.

**Scope remaining.** Full uncompressed c2048 runtime, disk timing overlap and distributed communication.
