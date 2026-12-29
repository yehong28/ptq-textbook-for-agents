# SQuAT — Spherical Lattice Vector Quantization-Aware Training

Coverage | Paper: pp. 1–24 of 24 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 8 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=t5Rr4kcINa#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=t5Rr4kcINa) · [Chair](https://openreview.net/forum?id=t5Rr4kcINa&noteId=5Ww4Y6Vmz8) · [Reject](https://openreview.net/forum?id=t5Rr4kcINa&noteId=pAwpONA3kA)

## Two interventions hide inside one training rule

The authors ask whether low-bit vector quantizers train better when their surrogate gradients respect the way directions and magnitudes are encoded. Eight weights share one E8-derived direction and one scalar gain. At 2.25 bits per weight, a 16-bit direction index and two gain bits fit exactly. The forward mapping stays fixed while both the trainable coordinates and the placement of the straight-through estimator (STE) change (Eqs. 5–14, pp. 4–6). In spherical coordinates, either STE produces a tangent gradient in the idealized normalization limit. The factored version uses the *quantized* gain and direction to set gradient contributions.

[J7ZN](https://openreview.net/forum?id=t5Rr4kcINa&noteId=UBSJuU7N8a) and [gQL3](https://openreview.net/forum?id=t5Rr4kcINa&noteId=B12rEPQHmg) see four combinations derived on pp. 15–17 and three tested in Table 10 (p. 22). Appendix E.4 nonetheless concludes that neither component suffices alone. The missing combination, spherical coordinates with a joint STE, provides the critical control.

The [completed comparison](https://openreview.net/forum?id=t5Rr4kcINa&noteId=MGvn3pFKrw) at 1B tokens changes the scientific reading.

| WikiText2 perplexity | Euclidean, joint | Euclidean, factored | Spherical, joint | Spherical, factored |
| --- | ---: | ---: | ---: | ---: |
| Llama-1B | 14.22 | 14.01 | 13.86 | 13.85 |
| Qwen-4B | 10.17 | 10.15 | 10.16 | 10.07 |

On Llama, switching coordinates alone captures 0.36 of 0.37 perplexity points. On Qwen the combination appears particularly useful, with gains on four [downstream metrics](https://openreview.net/forum?id=t5Rr4kcINa&noteId=e2izFXEflM) over spherical joint. The reply says only SQuAT improves Qwen, although both intermediate values are slightly below 10.17. Its 10.07 also differs from Table 1’s 10.03. Repeat all four cells with paired seeds before claiming necessity or a family-specific interaction.

## Separate the other claims

- [J7ZN](https://openreview.net/forum?id=t5Rr4kcINa&noteId=UBSJuU7N8a) also catches discrepancies between Tables 1 and 10 and Tables 2 and 5. The [authors](https://openreview.net/forum?id=t5Rr4kcINa&noteId=MAVYHzGzUW) attribute these to earlier reruns across machines, favor main-text values and limit generalization to E8 formats. The scalar rerun remains unreported here. [J7ZN stays positive](https://openreview.net/forum?id=t5Rr4kcINa&noteId=g7Wb1khEsk) before the fourth cell arrives.
- [gQL3](https://openreview.net/forum?id=t5Rr4kcINa&noteId=B12rEPQHmg) distinguishes a tangent gradient from an AdamW step after momentum and preconditioning. The [reply](https://openreview.net/forum?id=t5Rr4kcINa&noteId=NiU5cXee1H) narrows exact step geometry to SGD. Even the exact projection formula requires ignoring additive ε in Eq. 7. Figure 3’s 12.8× training speedup includes the teacher on A100, with checkpointing disabled for timing despite p. 18’s general protocol. [New inference kernels](https://openreview.net/forum?id=t5Rr4kcINa&noteId=42aBCbFbNJ) achieve 274 versus E8P12’s 273 tokens/s on Qwen at 2 bits, L40S, batch one. [gQL3 acknowledges resolution](https://openreview.net/forum?id=t5Rr4kcINa&noteId=Ko2jdjUGrD) while awaiting other models. Larger dense and MoE evidence remains open.
- [rztw](https://openreview.net/forum?id=t5Rr4kcINa&noteId=Ovv2pXLJgY) questions diminishing gains, the Llama-3B CSR reversal, sparse seeds, mixed comparisons and claims about optimal bit allocations. [Three seeds](https://openreview.net/forum?id=t5Rr4kcINa&noteId=Gh1rCfB31h) flip 1B-token CSR to 65.80 versus 65.70. The [revised interpretation](https://openreview.net/forum?id=t5Rr4kcINa&noteId=172Wtbmqsd) recasts frontiers as allocation sweeps and separates the initialization-dependent scalar comparison from the smaller training-rule gain. Table 9 (p. 21) already shows frozen directions tying full perplexity at 13.85 while losing downstream accuracy. [No further reviewer assessment](https://openreview.net/forum?id=t5Rr4kcINa&noteId=TQBUQVXmtV) is archived for this thread.

The [chair rejects](https://openreview.net/forum?id=t5Rr4kcINa&noteId=5Ww4Y6Vmz8) on remaining scale and attribution concerns. The strongest lesson is to estimate the marginal value of each intervention *conditional on the other*, separately by model and training horizon. Page 10 discloses AI coding and editing assistance. Revised appendix tables and kernels are described in discussion only.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [J7ZN](https://openreview.net/forum?id=t5Rr4kcINa&noteId=UBSJuU7N8a) | 70 | substantive | Locates two independent table discrepancies and the missing factorial cell. Maintains support before the decisive cell arrives. |
| [gQL3](https://openreview.net/forum?id=t5Rr4kcINa&noteId=B12rEPQHmg) | 70 | substantive | Separates gradients from optimizer steps, asks for training and decoding cost boundaries and explicitly tracks unresolved comparisons. No later appraisal of the four cells appears. |
| [rztw](https://openreview.net/forum?id=t5Rr4kcINa&noteId=Ovv2pXLJgY) | 70 | substantive | Uses shrinking differences over token budgets to motivate a transient-gain hypothesis and asks for the missing matched frontier. No follow-up tests the new seed evidence against the hypothesis. |

<!-- checked pages=1-24 reviews=all discussion=all -->
