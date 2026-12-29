# SmoothRot · Figure 3, migration strength

Page 3 image (workspace file `ptq/inbox/figure-queue/SmoothRot-p003.png`) · [Source PDF](https://arxiv.org/pdf/2506.05413v2#page=3) · [arXiv 2506.05413v2](https://arxiv.org/abs/2506.05413v2) · [Original notes](../../papers/SmoothRot.md)

**Only the seven sampled strengths from 0.35 to 0.65 inclusive beat QuaRot on all three curves.** The horizontal axis is migration strength α in steps of 0.05. The vertical axis is WikiText-2 perplexity, lower is better. Each same-color dashed line is a QuaRot reference. The main setup is W4A4 with a 4-bit KV cache and per-channel RTN weight quantization (§IV.A, pp. 3–4).

| Curve | QuaRot PPL from Table I | α markers below the dashed line | α selected by authors, p. 4 |
|---|---|---|---|
| Llama 2 7B, blue circles | 8.33 | 0.35 through 0.75 | 0.60 |
| Llama 3.1 8B, orange squares | 9.83 | 0.35 through 0.65 | 0.50 |
| Mistral V3 7B, green triangles | 6.41 | 0.15 through 0.70 | 0.45 |

**Boundary check.** At α = 0.70 the orange marker is about 0.04 PPL worse than its reference and the green marker about 0.01 better. These small signed differences follow from the PDF polylines and dashed lines, with approximately 20.7 PDF points per PPL. A single antialiased pixel can hide the green difference. The best green marker appears at α ≈ 0.40, less than 0.01 PPL from the 0.45 marker.

The p. 4 prose gives one approximate 0.35–0.70 range for the two Llama models. Their endpoints differ in the actual plot. No error bars establish that the marginal crossings survive changes in the calibration sample or rotation. A separate GPTQ comparison appears in Table IV.
