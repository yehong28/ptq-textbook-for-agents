# Fast Multivariate Time Series Generation via Sampling from a Spherical Manifold

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 10 author replies and 1 other comment, chair report and decision

[Manuscript](https://openreview.net/pdf?id=H2hUJf5Djl#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=H2hUJf5Djl) · [Chair](https://openreview.net/forum?id=H2hUJf5Djl&noteId=dTyDVucPlR) · [Reject](https://openreview.net/forum?id=H2hUJf5Djl&noteId=y7OcFyMVJJ)

## Which change actually helps a one-pass generator?

The authors project each encoded time series onto a fixed-radius sphere, repel its nearest neighbor within the minibatch using KoLeo and add latent noise during training. At inference they normalize an isotropic Gaussian draw and decode once (Eqs. 1–6, pp. 3–4). Normalization guarantees the radius. Whether the training codes cover the directions that will be sampled remains an empirical question.

The abstract attributes competitiveness to replacing the Gaussian prior with a sphere. Yet the comparison on pp. 7–8 changes geometry, noise and the penalty on latent information at once. Figure 6 studies the strength of repulsion on an earlier Sines configuration. The negative result on repeated decoding is better scoped. On six datasets it offers no consistent improvement, even though generated points often move closer to real encodings (pp. 8–9, 16–17).

## The requested controls move the main effect

[Yg5j](https://openreview.net/forum?id=H2hUJf5Djl&noteId=TO5RawpPc6) asks why a sphere should beat another well-matched prior. The [common response](https://openreview.net/forum?id=H2hUJf5Djl&noteId=cNpz6Ao89h) describes a new 1,040-model study across all six datasets. The [specific reply](https://openreview.net/forum?id=H2hUJf5Djl&noteId=cTItCcjaqq) compares aggregate distribution matching using maximum mean discrepancy (MMD) on Gaussian and spherical priors, then replaces spherical MMD with KoLeo, testing latent noise on and off. Most improvement reportedly comes before introducing the sphere, when the per-example variational penalty is replaced by aggregate matching. The [reviewer raises the score](https://openreview.net/forum?id=H2hUJf5Djl&noteId=XWsO8N8InZ).

[Uav3](https://openreview.net/forum?id=H2hUJf5Djl&noteId=aaIDjQSyXh) asks for the original spherical autoencoder, hyperspherical VAEs and stronger comparisons on difficult data. The [authors](https://openreview.net/forum?id=H2hUJf5Djl&noteId=gowr0uwLB7) acknowledge the image precedent, approximate some earlier settings and report that Gaussian MMD improves on the VAE on five datasets. Geometry alone gives mixed results. Noise becomes optional. They justify excluding irregularly sampled Diff-MN and concede weaker Energy performance. The [speed reply](https://openreview.net/forum?id=H2hUJf5Djl&noteId=54RemFGwsu) disclaims advantage over comparable single-pass generators. Figure 3’s 12–7,700× comparison uses different workloads and hardware (pp. 6–7).

[ER47](https://openreview.net/forum?id=H2hUJf5Djl&noteId=7MQPvQ3pJT) raises poor draws, memorization, batch dependence, temporal structure, tuning cost and reproducibility. [No draws are rejected](https://openreview.net/forum?id=H2hUJf5Djl&noteId=9RgB5JUaz4) and baseline numbers come from publications. [The implementation](https://openreview.net/forum?id=H2hUJf5Djl&noteId=9c6ZOTrDXB) guards the log distance with an epsilon of 10⁻⁸ and evaluates neighborhood gaps across the dataset, leaving batch size fixed. [Additional code is reported](https://openreview.net/forum?id=H2hUJf5Djl&noteId=6NpUP1Z2A6), with suggested baselines omitted. The [conditional study](https://openreview.net/forum?id=H2hUJf5Djl&noteId=xshpQ66ek4) uses one activity dataset. Figure 4 reports 84.1% to 90.6% with 110 synthetic samples supplementing 221 real ones, selecting the best **test** epoch of 100 (pp. 7, 13). This selection complicates claims about unseen performance.

## Keep the measurement finding

The [chair](https://openreview.net/forum?id=H2hUJf5Djl&noteId=dTyDVucPlR) credits the ablations and benchmark analysis but recommends [rejection](https://openreview.net/forum?id=H2hUJf5Djl&noteId=y7OcFyMVJJ) on novelty and comparisons. A memorizer receives perfect Context-FID on the training copy (Table 3, p. 16). The conventional predictor targets only the last channel from other channels. On Energy that channel is noise. Real versus real and real versus noise yield nearly identical errors (0.249 and 0.251, pp. 5–6, 14, 18). Run these controls before trying to improve a metric.

The [highlighted revision](https://openreview.net/forum?id=H2hUJf5Djl&noteId=pLx0gtCOHV) and [summary](https://openreview.net/forum?id=H2hUJf5Djl&noteId=wwY2ExtdRx) describe tests absent from the extracted original. Page 10 discloses AI-assisted retrieval, writing and code execution.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [ER47](https://openreview.net/forum?id=H2hUJf5Djl&noteId=7MQPvQ3pJT) | 60 | mixed | Identifies the duplicate-point singularity and local versus global coverage. Treats an earlier third-party rerun as the authors’ own and gives no account of the score update. |
| [Uav3](https://openreview.net/forum?id=H2hUJf5Djl&noteId=aaIDjQSyXh) | 70 | substantive | Separates matched-hardware speed from the missing comparison against other single-pass models and questions the earlier Sines configuration. Diff-MN’s observation protocol differs. |
| [Yg5j](https://openreview.net/forum?id=H2hUJf5Djl&noteId=TO5RawpPc6) | 60 | substantive | Calls for another deterministic prior with comparable distribution matching. The response shifts attribution, though the score update does not specify which evidence mattered. |

<!-- checked pages=1-18 reviews=all discussion=all -->
