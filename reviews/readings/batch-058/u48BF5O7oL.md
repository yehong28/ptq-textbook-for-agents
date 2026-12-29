# Efficient Bayesian DNN Compression through Sparse Quantized Sub-distributions

Coverage | Paper: pp. 1–17, all extracted text including references, through Appendix A | Reviews: 4/4 | Discussion: 7/7 archived responses and comments, chair report and decision

[ICLR 2025 manuscript · u48BF5O7oL](https://openreview.net/pdf?id=u48BF5O7oL) · [Reject](https://openreview.net/forum?id=u48BF5O7oL&noteId=EcqAB71B1U)

## What is being optimized

[Sections 3–4, pp. 4–6](https://openreview.net/pdf?id=u48BF5O7oL#page=4) want the decision to keep a weight and the choice of its shared replacement value to inform each other. Each weight receives a Bernoulli inclusion probability and a conditional Gaussian mixture over layer codebook centers. [Equations 9–12, pp. 6–7](https://openreview.net/pdf?id=u48BF5O7oL#page=7) bound mixture KL terms and make further approximations. Substituting the loss of the mean weights for the expected loss through a nonlinear network requires separate justification to preserve a bound. Also check the inclusion multiplier in the KL expression immediately above Eq. 12 against the final objective. [Algorithm 2, p. 8](https://openreview.net/pdf?id=u48BF5O7oL#page=8) imposes target sparsity by ranking inclusion scores, samples discrete means for the remaining weights, and averages predictions.

[Table 1, p. 9](https://openreview.net/pdf?id=u48BF5O7oL#page=9) has a 0.52 point loss on CIFAR-10 ResNet-20 with half the weights retained at four bits, rising to 1.47 at two bits, an exception to the sub-1.3 point description. Figure 2 tests averaging without pruning. [Table 2, p. 10](https://openreview.net/pdf?id=u48BF5O7oL#page=10) reports 1.66 F1 lost on BERT SQuAD at 25% nonzero and four bits, against OBC's 2.33 at 50% nonzero. That is a useful operating point. It changes sparsity along with the optimizer.

## Which objections moved

- [kfPy](https://openreview.net/forum?id=u48BF5O7oL&noteId=Lkdnk2n0Cb) accepted the joint motivation but challenged priority, unsupported language about HAQ, the comparison with DGMS given differences in scale and tasks, missing competitors and limited explanation. [The authors](https://openreview.net/forum?id=u48BF5O7oL&noteId=KfMHOlwtAD) conceded the broad combination was known, relocated novelty to variational optimization, revised the comparison and deferred the larger tests. [Their continuation](https://openreview.net/forum?id=u48BF5O7oL&noteId=EUqDMZMOb5) points to the prior ablation and averaging and defines T. [The follow-up](https://openreview.net/forum?id=u48BF5O7oL&noteId=RzGFWru80O) intended a score increase while retaining scale and visualization requests.
- [ECZE](https://openreview.net/forum?id=u48BF5O7oL&noteId=DpHa34TvhW) wanted modern language models, AWQ and actual competitors in Table 5. [The reply](https://openreview.net/forum?id=u48BF5O7oL&noteId=k48D2CeOq2) gives resource constraints and an operation-count argument. [Appendix A, p. 17](https://openreview.net/pdf?id=u48BF5O7oL#page=17) does include GPT-2, but 30.80 perplexity alone leaves the incremental cost of compression unknown.
- [9LAB](https://openreview.net/forum?id=u48BF5O7oL&noteId=g0o5J9gbr8) requested a different prior, more architectures and tasks, tuning details and explicit captions. [The authors](https://openreview.net/forum?id=u48BF5O7oL&noteId=BBC2pIb24y) addressed the prior and captions while deferring transfer. [The reviewer](https://openreview.net/forum?id=u48BF5O7oL&noteId=dsc68T0jbg) considered the concerns resolved and kept the score. [Table 3, p. 11](https://openreview.net/pdf?id=u48BF5O7oL#page=11) reports a striking 5.59 versus 44.04 point drop at 20% nonzero for spike-and-slab versus Gaussian. Reconcile the former with the apparent 3.19 drop for the same setting in Table 5 before quoting a precise effect.
- [Vowk](https://openreview.net/forum?id=u48BF5O7oL&noteId=uO1UY2fdLH) asked what a practitioner must spend and how to select the two compression controls given hardware. [The reply](https://openreview.net/forum?id=u48BF5O7oL&noteId=RAlnmNZqzv) establishes full training data, ten epochs for ResNets and three for BERT. The selection rule and hardware trade remain future work.

[The chair](https://openreview.net/forum?id=u48BF5O7oL&noteId=cFppqo6IxV) credited the formulation but judged contemporary comparisons and scale insufficient. The [rejection](https://openreview.net/forum?id=u48BF5O7oL&noteId=EcqAB71B1U) coexists with three archived ratings of six. The chair's report of no discussion should be distinguished from the two public follow-ups.

## What to take forward

Price the exact predictor that earned the score. The nominal 32× BERT row counts one bit per original weight in payload. A simple bitmap adds another bit, leaving 16× before codebooks, distributions or repeated draws. That example is one encoding. Report the packed size, single-draw latency and quality, then the extra bytes and passes for averaging ten predictions. Compare joint and sequential optimization at fixed training data, training budget, encoding and number of draws. Otherwise a genuine gain from averaging can be mistaken for a gain from optimizing the two decisions together.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer kfPy](https://openreview.net/forum?id=u48BF5O7oL&noteId=Lkdnk2n0Cb) | 70 | substantive | Identifies a concrete literature claim and revisits explanation and scale separately. The broad novelty objection lacks a matching algorithm. |
| [Reviewer ECZE](https://openreview.net/forum?id=u48BF5O7oL&noteId=DpHa34TvhW) | 50 | mixed | The missing Table 5 controls are identifiable. AWQ would require matching access to training data. |
| [Reviewer 9LAB](https://openreview.net/forum?id=u48BF5O7oL&noteId=g0o5J9gbr8) | 60 | substantive | Names a prior intervention that the authors test. The follow-up accepts broader coverage despite deferred tasks. |
| [Reviewer Vowk](https://openreview.net/forum?id=u48BF5O7oL&noteId=uO1UY2fdLH) | 60 | substantive | Asks for a hardware-conditioned choice among two controls. Does not propose or test an encoding. |

<!-- checked pages=1-17 reviews=all discussion=all -->
