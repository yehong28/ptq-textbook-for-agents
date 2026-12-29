# Pushing Gradient towards Zero — A Novel Pruning Method for Large Language Models

Coverage | Paper: pp. 1–11 of 11 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=IU4L7wiwxw#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=IU4L7wiwxw) · [Chair](https://openreview.net/forum?id=IU4L7wiwxw&noteId=qBlcGgjssM) · [Reject](https://openreview.net/forum?id=IU4L7wiwxw&noteId=RSEaA8L7Zp)

Pages 2 and 8 have garbled plot labels. The extra PTB and C4 results referred to as Appendix C in §6.1 appear under Appendix A.1, Tables 4–7.

## When does removing half the weights help?

PGZ tries to prune large language models without full retraining. Each output row can be reconstructed independently on fixed calibration activations. A Cholesky factor of their Gram matrix defines a transformed residual used to score deletions. The mask grows in steps, a modified Lion update adjusts remaining weights, and an optional four-bit operation intervenes between masking and reconstruction (§§4–5, pp. 3–5).

[NTSu](https://openreview.net/forum?id=IU4L7wiwxw&noteId=HqxbIth9y2) questions the cost of marginal gains. The size of the gain depends on the mask. WikiText-2 perplexity on LLaMA-7B moves from 7.23 for SparseGPT to 7.04 for PGZ under unrestricted 50% pruning. Requiring two removals per four weights increases the difference to 11.00 versus 9.71 (Table 1). On PTB, the 65B four-of-eight result goes the other way, 31.07 versus 31.55 (Table 4). A useful hypothesis is that repeated reconstruction helps when local constraints force early damage.

[ERPv](https://openreview.net/forum?id=IU4L7wiwxw&noteId=MNvdty0HJM) distinguishes the original model size on Figure 1's axis from retained weights and asks for pruning time by calibration size, inference latency, preprocessing constants and magnitude or AdaPrune controls. The 320 sequences of 2,048 tokens and 40 GB A100 in §6.1 describe a setup, leaving both timings unknown. [DWaW](https://openreview.net/forum?id=IU4L7wiwxw&noteId=k0ldXYzfsm) adds the missing Wanda comparison, robustness and scaling concerns. [ZRAv](https://openreview.net/forum?id=IU4L7wiwxw&noteId=f26Vu6jvnq) asks for the difference from SparseGPT, structured alternatives, a gradient-free control, instruction-tuned generation and subsequent fine-tuning. Table 2's six-task mean improves by 0.6 points on 7B, with individual losses including WinoGrande. Free generation remains open. The [chair](https://openreview.net/forum?id=IU4L7wiwxw&noteId=qBlcGgjssM) cites these gaps and presentation issues. No rebuttal is archived.

## Check what zero would mean under a mask

With a nonsingular factor L, Eq. 9's modified residual equals twice L times the weight change. Making it zero requires exactly the original row, usually infeasible under pruning. The squared component of Eq. 17 is four times the corresponding quadratic reconstruction loss, including damping if used. The absolute component changes the objective. A fixed-mask optimum requires stationarity only on free coordinates for the smooth problem. Compare the two losses on identical masks and then swap mask selectors at equal iterations. Finally verify the post-update weights still lie on the claimed four-bit grid. The nominal three-bit budget in §6.6 counts a bitmask and half as many four-bit entries. Actual packed bytes and a compatible kernel determine the deployment benefit.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [ERPv](https://openreview.net/forum?id=IU4L7wiwxw&noteId=MNvdty0HJM) | 70 | substantive | Locates missing preprocessing and axis definitions and separates calibration from inference time. Does not test the stationarity claim. |
| [NTSu](https://openreview.net/forum?id=IU4L7wiwxw&noteId=HqxbIth9y2) | 50 | superficial | Calls for comparative costs but treats gains as uniformly marginal across unlike mask patterns. |
| [DWaW](https://openreview.net/forum?id=IU4L7wiwxw&noteId=k0ldXYzfsm) | 60 | mixed | Identifies an omitted baseline already cited and separates preparation from serving. General robustness questions lack a test. |
| [ZRAv](https://openreview.net/forum?id=IU4L7wiwxw&noteId=f26Vu6jvnq) | 60 | substantive | Connects second-order overlap to a cheaper baseline and raises generation and fine-tuning. The name of the suggested baseline is ambiguous. |

<!-- checked pages=1-11 reviews=all discussion=all -->
