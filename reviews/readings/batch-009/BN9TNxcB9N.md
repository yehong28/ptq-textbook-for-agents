# Post-Calibration Topology Drift Reveals Operator-Dependent Numerical Sensitivity in Quantized Graph Neural Networks

Coverage | Paper: pp. 1–10 of 10 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision. The chair records no rebuttal

[Manuscript](https://openreview.net/pdf?id=BN9TNxcB9N#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=BN9TNxcB9N) · [Chair](https://openreview.net/forum?id=BN9TNxcB9N&noteId=yvUa2lGnor) · [Reject](https://openreview.net/forum?id=BN9TNxcB9N&noteId=PR7gsnweyo)

## What does rewiring isolate?

The authors train and calibrate on one graph, freeze the quantizer, then compare full-precision and quantized logits on the same rewired graph. Within the largest connected component they switch edges while preserving every node degree, all component memberships, features, labels and weights. This keeps the degree factors in a graph convolution fixed as its neighbors change. At each severity they cross five training seeds with ten rewiring seeds and bootstrap those two axes separately (pp. 3–4, 9). The 50 pairs share models and graphs.

The outcome is the Frobenius norm of the logit error divided by the current full-precision logit norm, less the corresponding ratio before rewiring (Eq. 4, p. 3). At edge-set Jaccard distance 0.40, ten of twelve external settings show positive changes. On Roman-empire the sign depends on the operator. W4A4 gives −0.005031 for GCN and +0.004918 for GraphSAGE. Extending training with validation-selected settings improves GCN performance but keeps the negative change (Table 2 and §4.3, p. 5).

## Three ways the explanation could change

[6hBc](https://openreview.net/forum?id=BN9TNxcB9N&noteId=g3ycMVnsD9) observes that holding absolute error fixed while shrinking the full-precision logit norm would itself raise the ratio. Recompute with the original denominator and plot both norms. Even with the published metric, the precision ranking depends on what sensitivity means. On Cora the largest shift adds 0.014040 at four bits against 0.000898 at eight, approximately **16% versus 19%** of the respective baseline means (p. 4). External baselines are missing. The reviewer requests clearer definitions, task consequences, additional heterophilous and temporal graphs, and tracking properties such as homophily that rewiring still alters.

[iWzb](https://openreview.net/forum?id=BN9TNxcB9N&noteId=um0wkZkYne) identifies another pathway. Quantized weights can introduce different errors as the operator changes even without activation calibration. Run weight-only, activation-only and combined quantization on the identical graph bank. Compare frozen and refreshed observers where applicable. Test rounding-error correlations **within severity**, since severity itself can move both variables. The paper gives no numerical comparison for the claim that component preservation makes little difference, and the reviewer flags missing code and unfinished text.

[rq72](https://openreview.net/forum?id=BN9TNxcB9N&noteId=d8Wg1wTEwh) asks whether inductive training already solves this problem, how the metric compares with conventional graph robustness tests and whether the sign persists for attention or isomorphism networks on larger graphs. Good full-precision performance on unseen graphs can coexist with large quantization discrepancy. Test both on the same interventions. The task check in Table 3 (p. 10) uses a separate Cora bank without component preservation. At severity 0.40 the W4A4 excess Macro-F1 gap has an interval spanning zero. The [chair](https://openreview.net/forum?id=BN9TNxcB9N&noteId=yvUa2lGnor) records unanimous rejection without rebuttal.

## A useful distinction for monitoring

On CiteSeer GraphSAGE, min–max recalibration never changes the hidden quantizer despite rising relative error. A percentile observer responds more often but improves CiteSeer W4A4 and worsens W8A8 (p. 5). Validate two claims separately. Does a monitor respond to deployment changes, and does acting on its signal improve the chosen task outcome?

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [6hBc](https://openreview.net/forum?id=BN9TNxcB9N&noteId=g3ycMVnsD9) | 70 | substantive | Constructs a fixed-error denominator effect and proposes recomputation with the original logit norm. |
| [rq72](https://openreview.net/forum?id=BN9TNxcB9N&noteId=d8Wg1wTEwh) | 60 | substantive | Identifies inductive training as a competing explanation and asks for conventional robustness metrics. |
| [iWzb](https://openreview.net/forum?id=BN9TNxcB9N&noteId=um0wkZkYne) | 70 | substantive | Points to a weight-only pathway for the same effect and proposes precision-specific controls to distinguish it. |

<!-- checked pages=1-10 reviews=all discussion=all -->
