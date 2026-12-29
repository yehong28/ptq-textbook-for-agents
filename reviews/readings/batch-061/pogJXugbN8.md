# BAFFLE — A Baseline of Backpropagation-Free Federated Learning

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=pogJXugbN8#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=pogJXugbN8) · [Chair](https://openreview.net/forum?id=pogJXugbN8&noteId=RIqWkSsQmN) · [Reject](https://openreview.net/forum?id=pogJXugbN8&noteId=6SoUBaixqC)

## Which training regime delivers which saving?

BAFFLE aims to let clients with little memory train using forward passes alone. Clients share seeded Gaussian perturbations, evaluate loss differences locally and communicate scalar measurements for aggregation. Algorithm 1 and §3.2 (pp. 3–5) save uplink bytes per batch, with model updates still downloaded. Tables 1–2 instead use one epoch of local optimization per round. In this regime each client stores extra state proportional to model size and uploads as many bytes as FedAvg (pp. 5, 8).

[7JpN](https://openreview.net/forum?id=pogJXugbN8&noteId=ebgb2owIUT) asks for a matched FedZO comparison, local step and optimizer accounting, partial participation, actual runtime and a credible trusted-device demonstration. Table 1 supplies part of the answer. The 95.17% MNIST result quoted against FedZO uses 500 perturbations on WRN-10-2. Comparing 20 with 1,000 communication rounds still leaves work per round uncontrolled. Even the estimate of K/5 times backpropagation cost (§4.4) needs an explicit count of directions versus passes, since central differences require two evaluations per direction.

[vF9m](https://openreview.net/forum?id=pogJXugbN8&noteId=BmaGJA7iSW) asks about larger networks and client pools, unclear backpropagation baselines and quantitative evidence for robustness. Appendix E's real-versus-noise distributions cannot establish a privacy guarantee. [MdFM](https://openreview.net/forum?id=pogJXugbN8&noteId=A9bsNyFYOl) asks when to prefer this trade-off and whether federation matters. CIFAR-10 WRN accuracy at K = 1,000 is 58.63 versus 62.29 with backpropagation in Table 1 and 43.42 versus 51.18 in Table 2. Client count also changes tenfold. A centralized control and partial participation at fixed client count would separate representation of client diversity from estimator noise.

## An inference program can leave the inference hardware's domain

[9br4](https://openreview.net/forum?id=pogJXugbN8&noteId=4oy7NATMQ5) identifies a decisive deployment question. Perturbing every weight can move values off the supported quantization grid and destroy sparsity. Verify that the perturbed models still run on the target accelerator and compare with checkpointed backpropagation at a fixed memory ceiling. Table 4's MobileNet peak of 289 versus 5,271 MB yields 5.48% in the reverse direction to its caption and still exceeds the 90 MB example on p. 9. The review also requests prior evolution strategies and normalization comparisons, the actual aggregation representation and a useful finite-sample constant.

Two independent checks sharpen the theory questions of 7JpN and MdFM. Equation 5 and Appendix A give an unbiased gradient for the **smoothed** objective. For a scalar cubic, Gaussian smoothing changes the derivative by three times the noise variance, contradicting exact finite-noise unbiasedness on p. 5. Even accurate gradient estimation alone would leave convergence of federated training open. In Appendix D (p. 19) the one-sided change retains the product of both layer perturbations applied to the input. The symmetric difference cancels that product. Equation 13 therefore cannot establish exact equivalence. The empirical ablation remains useful.

The [chair](https://openreview.net/forum?id=pogJXugbN8&noteId=RIqWkSsQmN) recommends rejection over novelty, limited theory and weak baseline performance. No author reply resolves these issues. Preserve the memory observation and ask for time to a common accuracy on genuinely constrained devices.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [7JpN](https://openreview.net/forum?id=pogJXugbN8&noteId=ebgb2owIUT) | 70 | substantive | Reconstructs the hidden work per round and distinguishes training inside a constrained environment from a general memory claim. Table 1 supplies one requested parameter. |
| [vF9m](https://openreview.net/forum?id=pogJXugbN8&noteId=BmaGJA7iSW) | 60 | mixed | Locates a comparison outside the experiments and a missing robustness control. The summary gives computational savings more credit than the paper warrants. |
| [MdFM](https://openreview.net/forum?id=pogJXugbN8&noteId=A9bsNyFYOl) | 60 | substantive | Proposes a decision curve and centralized control. The convexity question presumes a training convergence result beyond what the theorems address. |
| [9br4](https://openreview.net/forum?id=pogJXugbN8&noteId=4oy7NATMQ5) | 70 | substantive | Connects perturbations to executable weight formats and names a competing memory trade-off. The implementation concern remains a prediction without hardware measurements. |

<!-- checked pages=1-20 reviews=all discussion=all -->
