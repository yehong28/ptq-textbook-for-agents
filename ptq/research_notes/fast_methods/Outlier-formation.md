# Outlier formation · v1

[arXiv:2505.21670 v1](https://arxiv.org/pdf/2505.21670v1#page=5) · Intervention pp.4–6 and Table 2

**Mechanism.** Intervene at distinct points in the feed-forward path and propagate the modified state. Removing a large value before versus after a projection tests different functions.

**Reported result.** LLaMA3.1-8B WikiText perplexity starts at 6.941. Replacing the selected massive activations by their mean at y6 gives 7.026. At y7 the same kind of intervention gives 21281.49. GPT-2 at y7 instead moves from 14.795 to 14.841.

**Test to run.** Replace hard overwrites with matched quantization noise and measure the same sites. Loss of the contrast would limit transfer from lesion studies to PTQ.

**Unchecked.** Exact cross-architecture correspondence, actual quantized deployment and replication.
