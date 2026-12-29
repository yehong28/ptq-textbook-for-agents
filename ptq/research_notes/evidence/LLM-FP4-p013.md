# LLM-FP4 · Figures 4 and 5, format and module effects

Page 13 image (workspace file `ptq/inbox/figure-queue/LLM-FP4-p013.png`) · [Source PDF](https://arxiv.org/pdf/2310.16836v1#page=13) · [arXiv 2310.16836v1](https://arxiv.org/abs/2310.16836v1) · [Original notes](../../papers/LLM-FP4.md)

### Figure 4 · Quantitative BERT comparison

The horizontal groups are attention, intermediate and output modules, with panels for BERT layers 1, 5 and 12. The vertical axis gives MSE from 0 to 250, lower is better. As the preceding discussion on p. 12 explains, this comparison uses **8-bit** formats. From left to right the bars encode blue INT8, orange E2M5, green E3M4, red E4M3 and purple E5M2. No bar has a printed value.

| BERT module | Lowest MSE format | Layer 1 ≈ | Layer 5 ≈ | Layer 12 ≈ |
|---|---|---|---|---|
| Attention | E2M5 | 20.8 | 16.4 | 20.7 |
| Intermediate | E4M3 | 130 | 100 | 51.8 |
| Output | E3M4 | 9.7 | 2.7 | 0.8 |

The estimates use PDF rectangle heights scaled to the 0–250 axis. The purple bars for attention and intermediate hit the ceiling in all three panels. The visible graph gives only a lower bound of 250. Their underlying rectangles extend beyond the clipping region. Extrapolating from their heights gives roughly 596, 600 and 537 for attention and 600, 900 and 402 for intermediate, in layer order. [The CSV](plot_estimates.csv) flags these six separately among all 45 estimates. None is an author-printed measurement.

### Figure 5 · Qualitative structure

The left column shows BERT and the right DeiT-S. Each row contains three zero-based layer labels 0, 5 and 11. The axes are channel, token and absolute output activation. Rows cover attention output projections, intermediate or first MLP projections, and output or second MLP projections. The titles identify modules. No legend assigns a quantization format to these surfaces. Axis ranges vary.

BERT attention output and DeiT-S attention projection show narrow ridges in later layers. Some DeiT-S second MLP panels show isolated spikes. A ridge extending across tokens suggests a recurring channel outlier. This view gives no precise error statistic, controlled format comparison or shared magnitude scale. It also does not justify aligning layer 5 literally across the two figures, since the indexing differs.
