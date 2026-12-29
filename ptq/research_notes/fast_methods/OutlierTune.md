# OutlierTune · v1

[arXiv:2406.18832 v1](https://arxiv.org/pdf/2406.18832v1#page=7) · Method pp.4–5, Fig. 2 and Table 3

**Mechanism.** Move activation dequantization into weight preparation and center each activation channel at the midpoint of its observed extrema. The bias correction must reach downstream linear layers.

**Reported result.** Bloom-7B1 INT6 BoolQ accuracy is 62.63% versus 61.44% for SmoothQuant. At INT8, 63.12% versus 63.15% reverses the ordering. A gain at one width cannot be assumed at another.

**Test to run.** Isolate centering with identical scales and calibration samples. Include distribution shift because a single extreme can move the midpoint.

**Unchecked.** Handling of bias-free architectures, real throughput and execution.
