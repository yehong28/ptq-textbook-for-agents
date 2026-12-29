# AdaDim · v4

[arXiv:2309.15531 v4](https://arxiv.org/pdf/2309.15531v4#page=6) · §§3–4, Table 2a–b

**Mechanism.** Choose grouping along input or output channels by comparing round-to-nearest reconstruction errors per layer. GPTQ then operates on the selected orientation. Reordering and static groups are separate choices.

**Reported result.** LLaMA-V2-13B, five-shot MMLU under the main INT3 G128 protocol. Table 2a reports 50.56% for no per-input modules and 51.47% for QKV. In 2b, adaptive grouping with both reorder options reaches 52.68%, falling to 52.27% with static output groups.

**Test to run.** Hold both reorder policies fixed when comparing the dimension choices. A loss of advantage would implicate the reorder policy. Measure packed latency separately.

**Unchecked.** Seed variance, timing, precise kernel layout and independent execution.
