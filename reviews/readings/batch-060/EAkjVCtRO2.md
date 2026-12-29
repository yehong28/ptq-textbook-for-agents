# Variational quantization for state space models

Coverage | Paper: pp. 1–24 of 24 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 3 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=EAkjVCtRO2#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=EAkjVCtRO2) · [Chair](https://openreview.net/forum?id=EAkjVCtRO2&noteId=JR7rOoc7Ex) · [Reject](https://openreview.net/forum?id=EAkjVCtRO2&noteId=AkLAZwajS9)

## What does a discrete state buy the forecaster?

The authors use a hidden Markov chain to switch among Gaussian forecasts for heterogeneous time series. Each regime has a network producing distribution parameters for future steps. First the system trains emissions and an approximate posterior under a uniform prior. It then freezes emissions and fits transitions to the posterior (§2, pp. 3–5). Appendix A.2 describes recurrent networks for Fashion. Appendix B.2 substitutes fully connected layers for longer horizons. Quantization here refers to discrete regimes and a training analogy to VQ-VAE. There is no model-weight compression result.

[YnSQ](https://openreview.net/forum?id=EAkjVCtRO2&noteId=i8pFceWF5h) predicts that staging may hurt and asks how discrete variables are differentiated, whether longer horizons work and where the forecasting baselines are. The [response](https://openreview.net/forum?id=EAkjVCtRO2&noteId=eeaJTedC5q) points to added comparisons, including Informer and TimesNet and horizons up to 720 in Table 3. Appendix A.6 reports that joint training can assign all series the same trajectory. On Fashion with external signals, two stages improve mean absolute scaled error from 0.698 to 0.684 (Table 7). The reply never specifies the gradient estimator. Moreover, Eq. 1 has a finite-state Markov structure conditional on fixed history. A forward recursion can marginalize states, making exact likelihood training a relevant control despite §2.2's claim that missing states prevent computing likelihood.

[9MfL](https://openreview.net/forum?id=EAkjVCtRO2&noteId=dPM3PprsDd) asks what would make someone choose this over PatchTST, and requests component and network-size tests. The [answer](https://openreview.net/forum?id=EAkjVCtRO2&noteId=J4aR2ismzl) offers probabilistic forecasts and interpretable regimes. With external signals, fixing emission standard deviation at one worsens error to 0.710 and freezing the regime across the horizon to 0.696 (Tables 8–9, pp. 16–17). The size sweep covers the proposal. Table 6 lists baseline sizes without equivalent sweeps. [pvUL](https://openreview.net/forum?id=EAkjVCtRO2&noteId=dY4TbMco41) identifies notation and figure ambiguities. The [authors](https://openreview.net/forum?id=EAkjVCtRO2&noteId=bbU68UgMMW) clarify that the illustrated sequence is sampled.

## Two checks that positive reviews missed

Appendix A.4, p. 14 explicitly selects Fashion configurations by **test-set** error for the proposed approach and several baselines. Ten seeds estimate training variability after selection. They do not restore an untouched evaluation period. The purported nonstationary subset also consists of the worst seasonal-naive test forecasts (§3.1.3). Report it as a retrospective difficulty slice and repeat selection on earlier rolling windows.

Averaging absolute error across simulated trajectories (Table 2) can favor a distribution concentrated on the conditional median. Use a proper scoring rule and check interval coverage before claiming calibrated uncertainty. The [chair](https://openreview.net/forum?id=EAkjVCtRO2&noteId=JR7rOoc7Ex) rejects despite three 6s, asking for direct comparison to earlier switching and latent generative models. Such a comparison could separate benefits of training order, the external signal and the Markov structure.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [YnSQ](https://openreview.net/forum?id=EAkjVCtRO2&noteId=i8pFceWF5h) | 60 | substantive | Makes a falsifiable training-order prediction and flags the unspecified gradient. The staging prediction does not hold on Fashion. |
| [9MfL](https://openreview.net/forum?id=EAkjVCtRO2&noteId=dPM3PprsDd) | 60 | substantive | Turns a close forecasting comparison into a model-selection question and obtains useful ablations. Misses the test-set selection. |
| [pvUL](https://openreview.net/forum?id=EAkjVCtRO2&noteId=dY4TbMco41) | 60 | mixed | Locates a mislabeled metric and ambiguous example. The positive empirical assessment lacks comparable scrutiny. |

<!-- checked pages=1-24 reviews=all discussion=all -->
