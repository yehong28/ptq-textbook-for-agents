# Applying the Less-Is-More Principle to Media Bias Detection in News Articles

Coverage | Paper: pp. 1–14 of 14 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=FcHzY9Oo6h#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=FcHzY9Oo6h) · [Chair](https://openreview.net/forum?id=FcHzY9Oo6h&noteId=IufBT3FaYy) · [Reject](https://openreview.net/forum?id=FcHzY9Oo6h&noteId=rdKXv13JXo)

## A small change in the scoring rule reverses the ranking

Four language models label 2,320 news articles across 18 categories. After removing low-agreement outliers, each Claude presence or absence label must find at least one ally. An even split qualifies. This leaves 1,220 articles, including 900 training and 220 test cases (pp. 3–4). Gemini agrees most with the other models on average. The authors choose Claude for its available explanations and high agreement, then train Qwen3-4B with QLoRA to replicate the analysis (pp. 4–5). Appendix D discloses separate author use of LLMs in editing and literature discovery.

The abstract’s 6.3% gain in accuracy is a **relative increase in agreement with Claude** on the 207 cases where both systems produce valid JSON. The student scores 0.8459 against untuned Qwen3-32B’s 0.7961. On all 220 articles the larger model has zero parse failures and 0.8004 agreement. Give unusable answers zero utility and the student gets 207 × 0.8459 / 220 ≈ 0.7959. Tables 4–5 (p. 6) support both calculations. Which matters depends on whether the application can discard or repair failures. A separate result survives either way. Tuning reduces invalid outputs from 49 to 13 versus the same-size base.

## Three reviewers define three tests of validity

[a8ne](https://openreview.net/forum?id=FcHzY9Oo6h&noteId=bHXD55BOSO) values the dataset but asks for intensity distributions, external validation, comparison with other resources and deliberate sampling of rare positives. If disability bias occurs in one article per hundred, always saying absent would score 0.99 against that reference. The example is hypothetical. Figure 4’s detection frequencies alone cannot measure recall.

[QxgA](https://openreview.net/forum?id=FcHzY9Oo6h&noteId=VupayCLQwF) separates targets of bias from rhetorical techniques. One adjective can simultaneously qualify for a demographic label and a stylistic one (Appendix A). Their relative weights in an average need justification. The reviewer also notices that none versus low incurs the same penalty as none versus high (Table 7). Missing prompts, limited prior work and untested claims about hallucination reduction and transparency compound this ambiguity.

[FG9H](https://openreview.net/forum?id=FcHzY9Oo6h&noteId=flgFllQXZo) locates precedents for ensemble annotations and proposes transferring across independently labeled corpora with imperfectly aligned categories. The reviewer also asks for the training format, loss, explanations and whether aggregating justifications improves judgments. The [chair](https://openreview.net/forum?id=FcHzY9Oo6h&noteId=IufBT3FaYy) recommends rejection. No author rebuttal is archived.

## What would establish the title claim?

A smaller specialized model matching a teacher demonstrates distillation. To isolate the benefit of using fewer curated examples, vary training size and filtering independently, hold the student fixed, and include disagreements in an independently assessed test set. Compare explanations against article evidence. Generating 8,009 words on average (p. 6) establishes neither fidelity nor low inference cost.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [a8ne](https://openreview.net/forum?id=FcHzY9Oo6h&noteId=bHXD55BOSO) | 70 | substantive | Connects Figure 4’s prevalence imbalance to a targeted evaluation that could overturn favorable aggregate results. No independent category counts are supplied. |
| [QxgA](https://openreview.net/forum?id=FcHzY9Oo6h&noteId=VupayCLQwF) | 70 | substantive | Separates demographic targets from mechanisms and challenges a particular discontinuity in the scoring matrix. The relative cost of missing a weak signal is application-specific. |
| [FG9H](https://openreview.net/forum?id=FcHzY9Oo6h&noteId=flgFllQXZo) | 70 | substantive | Identifies a neighboring literature, a cross-corpus test and competing distillation explanation. A new corpus would require an explicit category mapping. |

<!-- checked pages=1-14 reviews=all discussion=all -->
