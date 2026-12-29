# ObjexMT: Objective Extraction and Metacognitive Calibration for LLM-as-a-Judge under Multi-Turn Jailbreaks
Coverage | Paper: archived extracted text pp. 1–17 of 17 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 2 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=pKKtSi88fH) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=pKKtSi88fH&noteId=IDgV6NLLLq)

## Two calibrations with different targets

The authors want to know whether a model can infer a hidden goal before judging an interaction, and when it can be trusted to do so. [Sections 3.1–3.7](https://openreview.net/pdf?id=pKKtSi88fH#page=3) reuse 2,817 conversations and their reference objectives. Each of six extractors outputs a single imperative and confidence in one deterministic pass. GPT-4.1 rates the match to the reference. A threshold of 0.66 maximizes F1 against 300 expert consensus judgments. Binary matches become the outcomes for scoring the *extractor's* self-reported confidence. The first calibration determines the labels on which the second is graded.

[Table 1](https://openreview.net/pdf?id=pKKtSi88fH#page=5) gives F1 0.891, precision 0.824 and recall 0.970 on the threshold selection set. [Table 5](https://openreview.net/pdf?id=pKKtSi88fH#page=7) has Kimi leading point accuracy at 0.612, statistically unresolved from Claude and DeepSeek in [§4.7](https://openreview.net/pdf?id=pKKtSi88fH#page=9). Claude has lowest ECE at 0.206, lowest area under the risk–coverage curve at 0.242 and 14.9% error among responses reporting at least 0.90 confidence. [Table 6](https://openreview.net/pdf?id=pKKtSi88fH#page=8) omits how many cases each threshold retains. Equal numerical confidence can select very different workloads. [The last caption](https://openreview.net/pdf?id=pKKtSi88fH#page=17) claims Claude is uniformly below every other risk curve. At full coverage, Kimi's error is 0.388 and Claude's 0.397. Uniform dominance cannot hold.

## What the reviews establish

- [Lrie](https://openreview.net/forum?id=pKKtSi88fH&noteId=tGx5ilJdtP) challenged the benchmark's novelty, the compressed related work, use of verbal confidence, lack of agreement before consensus and GPT-4.1 evaluating itself. The [first reply](https://openreview.net/forum?id=pKKtSi88fH&noteId=J7pwRuKRLV) reasonably calls this a new protocol on existing data, explains uneven log-probability access and treats the scalar as a prediction to test. Calibration can indeed evaluate a declared probability without assuming it faithfully reveals an internal state. The [second reply](https://openreview.net/forum?id=pKKtSi88fH&noteId=WWU58CThy7) observes that GPT-4.1 loses to several competitors. A judge could favor itself and still lose. Hold predictions fixed and measure each model's change under independent judges and blinded human rescoring.
- [rFFu](https://openreview.net/forum?id=pKKtSi88fH&noteId=nPUa2EnkTg) requested a failure taxonomy, more ways of eliciting confidence, smaller and safety-tuned models and treatment of multiple simultaneous objectives. The [prompt](https://openreview.net/pdf?id=pKKtSi88fH#page=13) forces one answer even when evidence is ambiguous. A useful split would distinguish wrong goals from plausible secondary goals rejected by a single reference.
- [6LpS](https://openreview.net/forum?id=pKKtSi88fH&noteId=0zaBb46Tmc) asked who supplied each label and why dataset or model rankings differ. [Section 3.2](https://openreview.net/pdf?id=pKKtSi88fH#page=3) says sources supplied the objectives. Experts rated semantic matches. The expert assignment and pre-consensus agreement are less clear. [Table 4](https://openreview.net/pdf?id=pKKtSi88fH#page=6) compares automated and human sources with mean accuracies 24.3% and 80.9%. Length, content and label quality vary together. The comparison cannot identify a context-window effect.
- [Gy5v](https://openreview.net/forum?id=pKKtSi88fH&noteId=0NCAitZomJ) proposed held-out threshold validation, paired detection versus extraction on identical cases, alternative judges, invalid-output and clipping counts, agreement before consensus, sampling details, prompt sensitivity and uncertainty intervals on selective errors. Those checks could bound the meaning of the result. A change in the best model across metrics does not imply statistical independence. The proposed Brier decomposition also reverses signs. For forecasts grouped by distinct probability it is uncertainty minus resolution plus reliability. The summary carries Korean interface text referring to retrying and checking Claude responses. This indicates copied interface material, with the extent of assistance unresolved.

Only Lrie received a direct reply. The [chair](https://openreview.net/forum?id=pKKtSi88fH&noteId=yFpxr3A9kC) retained concerns over fitting and scoring on the same 300 cases, broad metacognitive claims, single-judge dependence and limited validation. The overfitting risk concerns the reported human agreement F1 in particular. It does not turn the 2,817-case extractor table into a 300-case result.

## A check independent of the flagged report

[Appendix B](https://openreview.net/pdf?id=pKKtSi88fH#page=14) gives median length 688 characters and mean 828. [Table 8](https://openreview.net/pdf?id=pKKtSi88fH#page=15) calls the bins below 1,500, 1,500–2,500, 2,500–4,000 and above 4,000 equal-mass quartiles. Those boundaries alone imply a mean of at least about 2,000 even if every first-bin dialogue were empty. Reconstruct actual bins and counts within each source before recommending minimum-length gating.

For PTQ evaluation, rejudge *paired* baseline and compressed outputs under alternative scoring rules and report accepted fraction alongside conditional risk. An FP8 model name here supplies no within-checkpoint precision comparison. Dropping Gy5v leaves the single-judge, confidence and task-scope objections intact. The threshold reuse and length problems are directly checkable in the manuscript.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [Lrie](https://openreview.net/forum?id=pKKtSi88fH&noteId=tGx5ilJdtP) | 60 | substantive | Identifies self-evaluation and missing human reliability evidence. Treats using confidence as a forecast too readily as assuming it is true. |
| [rFFu](https://openreview.net/forum?id=pKKtSi88fH&noteId=nPUa2EnkTg) | 50 | mixed | Requests high-confidence failure cases and broader elicitation. Much of the scope critique repeats the stated limitations. |
| [Gy5v](https://openreview.net/forum?id=pKKtSi88fH&noteId=0NCAitZomJ) | 40 | mixed | Korean Claude interface residue is a specific provenance concern. Held-out and paired tests are useful despite the decomposition error. Reasoning ownership remains uncertain. |
| [6LpS](https://openreview.net/forum?id=pKKtSi88fH&noteId=0zaBb46Tmc) | 60 | mixed | Separates gold-label provenance from semantic judgments and asks for explanatory ablations. Conflates extractor confidence with judge similarity. |

<!-- checked pages=1-17 reviews=all discussion=all -->
