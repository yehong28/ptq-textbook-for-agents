# SINQ · v4

[arXiv:2509.22944 v4](https://arxiv.org/pdf/2509.22944v4#page=5) · Algorithm 1 discussion and Table 1

**Mechanism.** Iteratively balance row and column standard deviations without activation samples. The approach assumes weight imbalance is informative about quantization error despite unknown inputs.

**Reported result.** Qwen3-32B three-bit weight-only WikiText-2 perplexity is 30.78 for the authors’ RTN, 11.26 for Hadamard plus RTN, 9.09 for HQQ and 8.79 for SINQ. The HQQ and SINQ memory figures are 17.62 and 17.61 GB.

**Test to run.** Compare with HQQ and a single normalization pass on the same weak and strong RTN checkpoints. The smaller strong-baseline margin is the relevant target.

**Unchecked.** Timing, exact memory protocol and independent implementation checks.
