# Coupled quantization · Figures 6 and 7, channel structure

Page 17 image (workspace file `ptq/inbox/figure-queue/CoupledQuantization-p017.png`) · [Source PDF](https://arxiv.org/pdf/2405.03917v1#page=17) · [arXiv 2405.03917v1](https://arxiv.org/abs/2405.03917v1) · [Original notes](../../papers/CoupledQuantization.md)

**The two figures cover LLaMA-7B on WikiText-2 and describe different activations.** Neither caption identifies a quantized precision or a treatment comparison.

### Figure 6 · Value channels

Each of the 32 layers has a 32 × 32 correlation matrix of its first 32 value channels. Both axes are channel index 0–31. The color scale runs from blue (−1) through white (0) to red (+1). The red diagonal is self-correlation. Most off-diagonal entries look pale. Layer 2 has a small set of very strong signed pairs. Layers 31 and 32 have a broader patchwork of red and blue. Compare the relatively pale panels 17, 18, 25 and 30. The late-layer effect varies by layer and channel pair. No numerical off-diagonal values are printed.

### Figure 7 · Key channels

Rows select layers 1, 3, 16 and 32. Blue marks show paired activations. Each plot uses an even-numbered channel horizontally and the next odd channel vertically, from (0, 1) to (14, 15). The page gives no numerical amplitude scale. In layer 1 the first pair bends, (6, 7) separates into clusters, (12, 13) slopes upward and (14, 15) slopes downward. In layer 3 the (10, 11) pair remains strongly elongated. Layers 16 and 32 show more compact clouds, including some isolated clusters in layer 16 and visible tilt at (14, 15) in layer 32.

**Interpretation.** A pair-specific codebook could help some early keys, but these selected channels alone cannot show a general gain. Values and keys need separate tests. A useful control would shuffle channel pairings within a layer while holding the codebook budget, calibration sample and stored metadata fixed.
