# FedQLoRA: Federated Quantization-Aware LoRA for Large Language Models
Coverage | Paper: archived extracted text pp. 1–12 of 12 through references. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=uWMQxtmyYz) · ICLR 2025 · [Rejected](https://openreview.net/forum?id=uWMQxtmyYz&noteId=0DRznAJvxr)

## Can a local adapter identify the weight error?

[Figure 1](https://openreview.net/pdf?id=uWMQxtmyYz#page=2) reports a four-client federation sharing adapters across two 2-bit and two 4-bit models doing worse than either homogeneous setup. The authors' explanation is that the local adapter spends capacity on two jobs, correcting the local quantizer and learning the task. Averaging it exports one client's compensation to another client with different errors. The proposal keeps a private low-rank correction and shares a second adapter. [Equations 10–17](https://openreview.net/pdf?id=uWMQxtmyYz#page=5) first describe an oracle decomposition with the original weights. Without these, the client fits an adapter, adds it to the decoded model as a surrogate original and estimates the residual from requantization. The [iterative version](https://openreview.net/pdf?id=uWMQxtmyYz#page=7) refreshes the private part using aggregated information as well as the previous correction.

An important distinction in [§2.2](https://openreview.net/pdf?id=uWMQxtmyYz#page=3) is that clients may even start from different underlying models of the same shape. Holding those weights fixed is essential to isolate bit width. [Tables 1–2](https://openreview.net/pdf?id=uWMQxtmyYz#page=8) use multilingual DistilBERT, two news classification tasks, two precisions and up to ten clients. With ten non-IID clients on XGLUE NC the iterative method reaches 61.6% against 59.0 static and 58.4 for truncating all to the lowest precision. On 20 Newsgroups the same comparison gives 34.9, 32.7 and 29.4, but local training reaches 34.4 and beats all three on reported F1. The listed micro-F1 and accuracy also differ where single-label multiclass micro-F1 on the same observations should equal accuracy. Clarify averaging, labels included and the claimed equal bit split with odd client counts.

## Four objections with different consequences

[shaa, 3](https://openreview.net/forum?id=uWMQxtmyYz&noteId=EHdL0bXWk0) questioned why the server could not standardize everyone to two bits and asked for a distinction between model and data heterogeneity, personalized baselines, participation variation, other precisions, overhead and larger generative models. The motivating plot is Figure 1, despite the review's Table 1 reference. H-LoRA-T already attempts the low-precision alternative. What remains missing is a controlled comparison using the same algorithm and hardware budgets across uniform and mixed allocations. The practicality objection depends on who controls model distribution.

[MsA2, 5](https://openreview.net/forum?id=uWMQxtmyYz&noteId=edmZnIfYfH) connected the SVD step to LoftQ and asked who sees the original during initialization. Figure 1 includes LoftQ as a motivating comparison, which alone does not establish that deployment requires the original. The decisive suggestion is to measure residual agreement directly in simulation. A benchmark designer can access an original unavailable to a client. This also turns the novelty question into a measurable gap between oracle and estimated compensation.

[mWVv, 5](https://openreview.net/forum?id=uWMQxtmyYz&noteId=lNuwvPVQHr) independently requested that validation, then supplied a competing explanation. Precision alters the feature distribution even with identical raw data. Any local personalization layer might accommodate that shift. A same-rank personalized adapter trained on task loss is thus a mechanism control. The reviewer also sought different architectures and tasks such as QA.

[Lsyx, 3](https://openreview.net/forum?id=uWMQxtmyYz&noteId=J0gVAVC46m) asked for peak client memory, end-to-end time, client and model scaling, a convergence argument and the actual aggregation rule. Fitting two small adapters need not imply ability to hold a floating-point model. Measure temporary decompositions and decoded buffers. [Figure 5](https://openreview.net/pdf?id=uWMQxtmyYz#page=9) counts rounds, leaving cost per round open. Equations 17 and 21 specify a candidate averaging rule, but the bias argument in [Eq. 9](https://openreview.net/pdf?id=uWMQxtmyYz#page=5) averages products, whereas implementation equations average factors separately. Multiplying the two means introduces cross-client terms even at a fixed precision.

The [chair](https://openreview.net/forum?id=uWMQxtmyYz&noteId=oGVpZGkeZN) cites weak scenario justification, scale, personalization, estimation, convergence and overlap with LoftQ. No author reply was submitted.

## Textbook consequence

Accuracy gains alone cannot establish recovery of the original quantization residual. Equation 7 matches an expected projection. For centered inputs that expectation vanishes for every fixed discrepancy, so the matrix equality in Eq. 8 does not follow. The simplification from Eq. 14 to 15 also needs translation compatibility of the quantizer with decoded grid values. Idempotence alone is insufficient when clipping or scales change.

Hold the pretrained checkpoint and partitions fixed. Cross precision assignments with data assignments. Compare the oracle truncated residual, estimated residual, an equally sized personal adapter and the same estimator with corrections swapped across clients. Record residual alignment, held-out activation error and task scores per client. If transfer tracks quantizer identity across different data partitions, the correction story gains support. If it tracks client data even after changing precision, personalization is a better explanation.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [shaa](https://openreview.net/forum?id=uWMQxtmyYz&noteId=EHdL0bXWk0) | 60 | substantive | Identifies the uniform low-bit option and separates two sources of heterogeneity. Overlooks the partial truncation comparison in the main tables. |
| [MsA2](https://openreview.net/forum?id=uWMQxtmyYz&noteId=edmZnIfYfH) | 70 | substantive | Connects initialization to unavailable original weights and proposes a direct check in simulation. The motivating LoftQ plot is ambiguous evidence about initialization. |
| [mWVv](https://openreview.net/forum?id=uWMQxtmyYz&noteId=lNuwvPVQHr) | 70 | substantive | Reframes precision as a shift in intermediate features and motivates a matched personalized control. Gives no independent residual measurements. |
| [Lsyx](https://openreview.net/forum?id=uWMQxtmyYz&noteId=J0gVAVC46m) | 60 | mixed | Asks for peak memory and elapsed time alongside rounds. Treats quantization-aware adaptation as potentially equivalent in cost to storing the full model without measuring either. |

<!-- checked pages=1-12 reviews=all discussion=all -->
