# OffQ · v1

[arXiv:2606.07116 v1](https://arxiv.org/pdf/2606.07116v1#page=16) · §3.1, Fig. 1 and Table 3

**Mechanism.** Concentrate a structured outlier along a principal direction, permute channels and spread that contribution as group offsets. Its usefulness depends on whether the dominant structure persists.

**Reported result.** Qwen2.5-1.5B W4A4KV4. OffQ reports WikiText perplexity 11.35 and eight-task average 57.53%. ResQ gives 12.5 and 55.26%. The caption identifies the ResQ row and several other baselines as imported results.

**Test to run.** Rerun the strongest baseline with the same evaluation pipeline. Replace the fitted principal direction by a shuffled one. A tie would weaken attribution to learned structure.

**Unchecked.** Baseline checkpoint identity, implementation overhead and independent execution.
