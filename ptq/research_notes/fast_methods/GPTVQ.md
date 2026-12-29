# GPTVQ · v2

[arXiv:2402.15319 v2](https://arxiv.org/pdf/2402.15319v2#page=8) · §4 Algorithm 1 and Table 2

**Mechanism.** Extend GPTQ compensation to groups represented by vector centroids. Vector dimension changes the set of joint reconstructions and the dictionary cost.

**Reported result.** In the 2.125-bit block of Table 2 on Llama-v2-7B, WikiText-2 perplexity decreases from 12.2 for 1D to 7.77 for 2D and 7.18 for 4D. Average zero-shot accuracy rises from 47.8% to 58.6% and 60.5%.

**Test to run.** Match actual index, scale and dictionary bytes and initialization cost. Benchmark gather throughput as dimension increases. A speed regression could outweigh the smaller 2D-to-4D gain.

**Unchecked.** Physical bytes by layer, mobile runtime and independent execution.
