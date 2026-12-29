# ShadowMoE: Graph-Conditioned Shadow Expert Representations for Mixed-Precision MoE Quantization
Coverage | Paper: archived extracted text pp. 1–15 of 15 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=wrjRMndnIC) · ICLR 2027 · [Rejected](https://openreview.net/forum?id=wrjRMndnIC&noteId=QhnrpA1Qiq)

The archived manuscript is headed *ShadowMoE, Learning Expert Vulnerability from MoE Routing Topology*. The forum uses the title above.

## Four experiments with four different targets

The motivating comparison in [§1](https://openreview.net/pdf?id=wrjRMndnIC#page=1) is two equally popular experts with different predecessors and successors. Does that difference predict how costly it is to compress each one? [Equations 4–10](https://openreview.net/pdf?id=wrjRMndnIC#page=3) aggregate products of router scores for experts handling the same token in adjacent layers, separately per prompt. A transformer receives expert identity, routing, activation and structural statistics and attends to observed predecessors and self. It learns missing links and masked feature groups. Activation-count-weighted pooling creates a persistent 256-dimensional vector per expert.

1. **Can routing links be recovered?** [Tables 3–5](https://openreview.net/pdf?id=wrjRMndnIC#page=12) give a useful failed control. Historical transition AUC .9790 was matched by router features alone at .9795. Removing target edges before message passing and withholding their explicit weights gave .9432 versus .8378 for a graph-free MLP. This supports a structural prediction result. A further audit should recompute degree and other graph-derived node features after removing edges. [Appendix A.3](https://openreview.net/pdf?id=wrjRMndnIC#page=11) specifies the attention and decoder restrictions more clearly than this preprocessing order.
2. **Can local error be predicted?** The FP8 and INT4 residual probes give R² .5405 and .5953. [Equation 11](https://openreview.net/pdf?id=wrjRMndnIC#page=5) separately defines local risk as positive loss change from perturbing one expert's three projections. The policy prior supplements embeddings with quantization and activation features. [Table 6](https://openreview.net/pdf?id=wrjRMndnIC#page=14) gives top-ten recall .29 with 5,000 labels and predictor rank correlation .2947 with 1,000. These quantities have different targets and training sets.
3. **Does a static allocation work?** [Table 1](https://openreview.net/pdf?id=wrjRMndnIC#page=7) reports 99.43% and 98.33% mean retention relative to FP8+Act across ten metrics from six tasks for Qwen3 and the paper's Mixtual V0.1. A 5-bit expert average with equally weighted INT4 and FP8 slots implies one quarter of the slots get FP8. It does not identify which experts received it. [Tables 7–8](https://openreview.net/pdf?id=wrjRMndnIC#page=14) establish differentiable search execution on one real layer and serving compatibility. Neither traces the main table's static policy back to the proposed loss.
4. **Can the sum predict complete policies?** The often-repeated Spearman .0580 rests on **six schemes** in Table 6. Predictor noise, clipping beneficial changes to zero, a narrow range of scheme losses and actual interactions remain competing explanations. Weak rank agreement here cannot identify relational effects.

## Where the reviews separate them

* [M9oV](https://openreview.net/forum?id=wrjRMndnIC&noteId=ttprXSljF6) valued cross-layer dependence and found an apparent method mismatch. The reviewer reports heuristic feature combination and sorting in the supplied stage 4 and 6 scripts, while [Equations 3 and 13](https://openreview.net/pdf?id=wrjRMndnIC#page=5) describe differentiable search. This is the reviewer's artifact observation. Calibration source, splits, precise score normalization, contribution features, hard export, the second checkpoint and baseline settings remain underspecified.
* [yhKN](https://openreview.net/forum?id=wrjRMndnIC&noteId=gdTr1OzzBl) accepted the link control and found the task results promising. They asked whether a pooled global graph or vulnerability alone works, how the missing experts are assigned and how the hard 5-bit policy was obtained. They also questioned GPTQ and QuaRot allocation rules, the meaning of activation quantization and native arithmetic on Ampere, compensation by unperturbed experts, easy tasks and absent realized storage and speed.
* [KCZJ](https://openreview.net/forum?id=wrjRMndnIC&noteId=KQzRLZeCRr) offered a result that could change the score. Hold the allocator and residuals fixed and remove the embedding or substitute the MLP embedding. They also pressed on near-chance INT4, baseline comparability, omitted expert-allocation, Hessian and rare-expert work, calibration cost versus greedy ranking, perplexity, math and code. A single metric exceeding FP8 is possible and deserves uncertainty estimates. Of 6,144 experts, 1,096 lack observed embeddings. A zero vector and missingness flag specify representation, leaving their exported precisions unknown.

No author reply is archived. The [chair](https://openreview.net/forum?id=wrjRMndnIC&noteId=BkAsAuiM0S) upheld the technical and evaluation objections and recommended rejection.

## Textbook correction

Treat routing graphs as a candidate source of incremental information. Compare matched policies on held-out prompts including first visits to unseen experts. Then quantize matched adjacent expert pairs singly and together and subtract the **signed measured** single-expert effects. Test whether true co-routing predicts that interaction beyond frequency, local damage and degree-preserving edge shuffles. This separates the motivating hypothesis from the ease of reconstructing a routing graph.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [M9oV](https://openreview.net/forum?id=wrjRMndnIC&noteId=ttprXSljF6) | 80 | substantive | Reports checking two specific implementation stages against the equations. Those supplied scripts remain a separate source. |
| [yhKN](https://openreview.net/forum?id=wrjRMndnIC&noteId=gdTr1OzzBl) | 60 | substantive | Identifies a pooled graph and vulnerability alone as useful alternatives. No independent check is visible. |
| [KCZJ](https://openreview.net/forum?id=wrjRMndnIC&noteId=KQzRLZeCRr) | 70 | substantive | Specifies what would change the score and freezes both the allocator and residuals to isolate embeddings. |

<!-- checked pages=1-15 reviews=all discussion=all -->
