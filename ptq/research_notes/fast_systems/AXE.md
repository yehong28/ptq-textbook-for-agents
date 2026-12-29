# AXE · Accumulator-Aware Post-Training Quantization for Large Language Models

[arXiv:2409.17092v2](https://arxiv.org/html/2409.17092v2) · Experiment setup and Appendix B.2 Tables 4–5

**Reported evidence.** Quantization uses one AMD MI210 64 GB. In the Pythia-160M OPTQ W4A8 test at a monolithic 20-bit accumulator, round-to-zero gives perplexity 1,798.7 versus 84.9 for nearest rounding and 194.8 for the hard constraint alone. At a monolithic 16-bit target, Table 5 gives 4,439 for OPTQ. The GPU is the quantization host. These figures measure accuracy under accumulator constraints.

**Control to run.** Fix model width and tile sizes, then compare staged and monolithic accumulation on a backend exposing the accumulator width. Count overflows directly.

**Scope remaining.** Actual reduced-width energy savings, throughput and independent hardware validation.
