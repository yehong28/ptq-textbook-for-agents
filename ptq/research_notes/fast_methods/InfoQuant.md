# InfoQuant · v2

[arXiv:2605.26175 v2](https://arxiv.org/pdf/2605.26175v2#page=7) · Method pp.4–5 and Table 2

**Mechanism.** A smoothed divergence analysis motivates a loss emphasizing large activation coordinates via softmax weights. The main variant uses block-diagonal rotations. The starred variant uses a global rotation.

**Reported result.** Qwen2.5-14B W4A4KV4. InfoQuant gives WikiText-2 perplexity 6.30 versus OSTQuant 6.37, while its nine-task average is 67.65% versus 67.81%. The 32B OSTQuant row is absent due to reported memory exhaustion.

**Test to run.** Keep the rotation structure fixed and vary the peak loss temperature. Check whether lower peaks predict held-out accuracy under shifted inputs.

**Unchecked.** Memory comparability, sensitivity to temperature and independent execution.
