# COMPRESSION AND ACCELERATION OF DEEP NEURAL NETWORKS: A VECTOR QUANTIZATION APPROACH
Coverage | Paper: archived extracted text pp. 1–18 of 18 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 4 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=NmaXXAiJJC) · ICLR 2024 · [Rejected](https://openreview.net/forum?id=NmaXXAiJJC&noteId=4cxBWi4PhS)

## A shared codebook still needs a fresh lookup table

The authors train networks that reuse a compact set of weight vectors across layers of compatible shapes. [Sections 3.1–3.3](https://openreview.net/pdf?id=NmaXXAiJJC#page=3) maintain underlying real weights, choose the nearest vector at each forward pass and pass gradients through to the weights. [Appendix A.1](https://openreview.net/pdf?id=NmaXXAiJJC#page=13) uses stopped-gradient codebook updates for CIFAR and moving averages on ImageNet. During inference the indices are fixed. [Section 3.4](https://openreview.net/pdf?id=NmaXXAiJJC#page=5) multiplies *each new input block* by every codeword once, gathers using those indices and sums over blocks. Arithmetic reuse occurs across output channels at a given input position.

For input dimension n and output dimension m, the paper's linear accounting gives nM + nm/B vs nm. The arithmetic ratio M/m + 1/B already predicts failure on narrow outputs or large dictionaries. It omits lookup construction traffic, irregular reads and residency. The convolution text also switches B to L and gives the table an output-channel dimension where the description suggests codeword count. Publish a shape trace and a peak working-set measurement before predicting latency.

## The concerns and evidence

- [hXiT](https://openreview.net/forum?id=NmaXXAiJJC&noteId=smpDFboB3g) asks about activation precision, global sharing, updates, speed and baseline deltas. [Authors](https://openreview.net/forum?id=NmaXXAiJJC&noteId=bYRZ8vxqcZ) specify floating activations in the main setup. [Appendix A.4](https://openreview.net/pdf?id=NmaXXAiJJC#page=15) separately tests eight-bit activations and weights. Baseline deltas contextualize different recipes but cannot replace absolute accuracy. [Table 6](https://openreview.net/pdf?id=NmaXXAiJJC#page=9) reports pretrained ResNet-50 at 76.35 vs a baseline of 76.82, a 0.47-point gap despite a printed 0.54. [Appendix A.8](https://openreview.net/pdf?id=NmaXXAiJJC#page=18) says the original pretrained checkpoint achieved 80.86. Identify the exact before-training comparator for each run.
- [JeiW](https://openreview.net/forum?id=NmaXXAiJJC&noteId=VwFHv3ZyOW) asks how varying activations permit a fixed table and requests group selection guidance and runtime. [The reply](https://openreview.net/forum?id=NmaXXAiJJC&noteId=IyK4YetiyC) explains building and discarding one table per layer, clarifies the diagram and defends originality. [Section 2](https://openreview.net/pdf?id=NmaXXAiJJC#page=3) already discusses block clustering and acceleration precedents. Sharing and training are the narrower hypotheses. [Table 4](https://openreview.net/pdf?id=NmaXXAiJJC#page=8) gives an instructive resource trade. One 64-entry VGG book yields 92.08% at 142.39M operations vs four local 16-entry books at 90.86% and 63.65M, both 0.42M equivalent parameters.
- [Be5z](https://openreview.net/forum?id=NmaXXAiJJC&noteId=OzpX9pZWir) points to optimized dense kernels, changing assignments, updates, comparators and classification-only scope. [Authors](https://openreview.net/forum?id=NmaXXAiJJC&noteId=AXYxJVkvoN) clarify simultaneous batch updates under Equation 1 and cite the smaller ResNet. Practical timing remains future work. A [separate reply](https://openreview.net/forum?id=NmaXXAiJJC&noteId=KhXTnsoSMo) to missing parent kvH7Nh7VW2 gives block ratios and no MobileNet tests. It cannot reconcile the 0.92 MB claim by itself. Appendix A.8 uses packed indices against DKM, whereas the main tables count byte indices in equivalent 32-bit units. A 32-entry dictionary needs five bits for fixed-width packing.

[The chair](https://openreview.net/forum?id=NmaXXAiJJC&noteId=FEAyUfheZw) credits compression but questions speed, clarity and evaluation. Preserve [Appendix A.2](https://openreview.net/pdf?id=NmaXXAiJJC#page=14), where nearest-code replacement appears less damaging for 64 than 16 entries and usage frequency poorly predicts damage. Test importance at equal substitution distance and layer exposure. Include a rescaled random dictionary against the [frozen transferred one](https://openreview.net/pdf?id=NmaXXAiJJC#page=16) to isolate learned structure.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [hXiT](https://openreview.net/forum?id=NmaXXAiJJC&noteId=smpDFboB3g) | 60 | mixed | Requests baseline provenance and practical speed and probes sharing. Parts of the update procedure already appear in the methods. |
| [JeiW](https://openreview.net/forum?id=NmaXXAiJJC&noteId=VwFHv3ZyOW) | 60 | substantive | Asks which table survives changing inputs and pushes for measured time. The suggestion of borrowed FLOP counts remains unverified. |
| [Be5z](https://openreview.net/forum?id=NmaXXAiJJC&noteId=OzpX9pZWir) | 70 | substantive | Contrasts gathers with optimized dense kernels and asks when assignments change relative to gradient updates. Overstates the originality of weight VQ. |

<!-- checked pages=1-18 reviews=all discussion=all -->
