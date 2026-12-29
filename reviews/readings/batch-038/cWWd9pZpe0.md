# HD-Fuse — Single-Pass Hallucination Detection via Confidence Reshaping with Conformal Likelihood-Ratio Fusion under Logprob-Only APIs

Coverage | Paper: pp. 1–18, all extracted text including references, including Supplement S1–S5 | Reviews: 4/4 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · cWWd9pZpe0](https://openreview.net/pdf?id=cWWd9pZpe0) · [Reject](https://openreview.net/forum?id=cWWd9pZpe0&noteId=bhPexOz4kU)

## What can be measured from one response

The target is wrong answers to short questions when the service exposes output log probabilities. [Eq. 1](https://openreview.net/pdf?id=cWWd9pZpe0#page=3) uses leading-token surprise, entropy, a probability gap and two lengths. [§§3.3–3.4](https://openreview.net/pdf?id=cWWd9pZpe0#page=4) add statistics of how the ranked probabilities change over three positions. Six fitted detectors contribute ranks weighted by cross-validated discrimination. [Eqs. 4–5](https://openreview.net/pdf?id=cWWd9pZpe0#page=5) then convert the combined score to a tail probability among correct responses. A strong ranking, an informative new feature and valid control of false alarms are three different achievements.

The authors evaluate four locally quantized models on two datasets with 250 labeled examples per cell for calibration. [Table 1](https://openreview.net/pdf?id=cWWd9pZpe0#page=6) reports mean AUC 0.835. That is evidence for supervised detection within cells. [Table 6](https://openreview.net/pdf?id=cWWd9pZpe0#page=8) measures 0.45 versus 2.20 seconds per query against five-sample SelfCheckGPT on one system. The stronger claim in [Figure 4](https://openreview.net/pdf?id=cWWd9pZpe0#page=9) of matching or beating it everywhere conflicts with Table 1's HaluEval Llama pair, 0.785 versus 0.799. The [hosted experiment](https://openreview.net/pdf?id=cWWd9pZpe0#page=18) also changes decoding temperature to 0.3 when the greedy interface suppresses alternatives.

## Four tests left open

[Yd2r](https://openreview.net/forum?id=cWWd9pZpe0&noteId=6jEVKIeTcL) asks whether the trajectory components add anything once the other detectors are combined and whether examples for calibration of tail probabilities were reserved. [Supplement S2.3](https://openreview.net/pdf?id=cWWd9pZpe0#page=15) describes fitting members, choosing weights and taking reference scores from the same 250 prompts. It specifies no independent conformal fold. Cross-validation to choose weights alone cannot establish exchangeability of in-sample reference scores with fresh scores. Fit the complete mapping, including rank references, before scoring a disjoint calibration set and then a final test set. [Table 5](https://openreview.net/pdf?id=cWWd9pZpe0#page=7) reports 0.058, 0.119 and 0.219 against nominal 0.05, 0.10 and 0.20 on templates. Realized deviations alone neither validate nor disprove a marginal guarantee.

[yNAJ](https://openreview.net/forum?id=cWWd9pZpe0&noteId=SEI2uV2mf3) flags the smaller gain in cross-validation, unclear logistic and drift models and unexplained Gaussian treatment of lengths. [Tables 3–4](https://openreview.net/pdf?id=cWWd9pZpe0#page=7) give ensemble advantages over logistic fusion of 0.011 on the original split and 0.006 under cross-validation. Both training size and evaluation instances change, so attributing the difference to calibration size is premature. [S5](https://openreview.net/pdf?id=cWWd9pZpe0#page=17) varies sample count for LDA alone. Repeat with the complete ensemble and identical test instances. The CV caption also says 500 prompts per cell although [§4](https://openreview.net/pdf?id=cWWd9pZpe0#page=5) specifies 478 on TruthfulQA.

[FExW](https://openreview.net/forum?id=cWWd9pZpe0&noteId=jF6mILeugH) credits timing, template caveats and negative findings but asks how much comes from labels, whether any version is unsupervised, and how a recurrent model fares with more data. DD-LRT trails by 0.016 with reported p = 0.055. That leaves the advantage uncertain. Test supervised alternatives with identical labels and charge calibration anew under model changes. Cross-family transfer in [S5](https://openreview.net/pdf?id=cWWd9pZpe0#page=17) can flag every example.

[qoha](https://openreview.net/forum?id=cWWd9pZpe0&noteId=dC6Tfc7w1w) supplies a cheap redundancy check. Under the exact exponential rank model, adjacent log probabilities differ by λ, so the proposed temperature can be derived from a gap. Estimating a slope over five noisy ranks could differ. The estimator and drift calculation need specification, individual deletions and examples where the simpler signal fails. The first three tokens are an especially weak basis for locating late errors. [WikiBio](https://openreview.net/pdf?id=cWWd9pZpe0#page=17) gives 0.547 window AUC versus 0.906 for a different passage-level uncertainty test.

The [chair](https://openreview.net/forum?id=cWWd9pZpe0&noteId=cldVggoJhT) cites unclear definitions and the length model and refers to rebuttal. No response or follow-up is archived here. [Authors](https://openreview.net/pdf?id=cWWd9pZpe0#page=10) disclose AI help with written English.

## Transfer to PTQ

Before claiming a new sensitivity statistic, reduce it algebraically under its own assumptions. Then compare the same fitted predictor with and without it. If calibration supplies a deployment guarantee, document exactly which examples fitted the score, which set the threshold and which evaluated it.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer Yd2r](https://openreview.net/forum?id=cWWd9pZpe0&noteId=6jEVKIeTcL) | 60 | substantive | Asks for conditional feature value and disjoint calibration. Stops short of cross-checking the supplement against the guarantee. |
| [Reviewer yNAJ](https://openreview.net/forum?id=cWWd9pZpe0&noteId=SEI2uV2mf3) | 60 | mixed | Compares the two reported gaps and spots undefined components. The split comparison cannot establish preferential selection. |
| [Reviewer FExW](https://openreview.net/forum?id=cWWd9pZpe0&noteId=jF6mILeugH) | 60 | substantive | Separates the label budget from ensemble value and quantifies the near alternatives. The proposed explanation still needs a controlled test. |
| [Reviewer qoha](https://openreview.net/forum?id=cWWd9pZpe0&noteId=dC6Tfc7w1w) | 70 | substantive | Derives the gap identity directly and allows for an alternative estimator. The identity alone cannot settle empirical redundancy. |

<!-- checked pages=1-18 reviews=all discussion=all -->
