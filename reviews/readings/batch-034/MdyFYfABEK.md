# How Evaluation Choices Affect MAUVE Scores and Generator Rankings

Coverage | Paper: pp. 1–24, all extracted text including references, through Appendix G. Reviewer artifact counts were not independently reproduced | Reviews: 3/3 | Discussion: 0/0 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · MdyFYfABEK](https://openreview.net/pdf?id=MdyFYfABEK) · [Reject](https://openreview.net/forum?id=MdyFYfABEK&noteId=Uj5r6Cogh5)

## When a different ruler changes the winning model

This paper studies the clustering step in a text evaluation metric. Quantization here assigns learned features to buckets. The connection to weight PTQ is how to audit model selection. [§3](https://openreview.net/pdf?id=MdyFYfABEK#page=4) fixes generated text and reference corpus, varies twelve feature models, three truncation lengths and five bucket counts, and compares the resulting spread with changing decoding settings. It also ranks seven generators by median over available decoding configurations. The distinction matters because changing a score's numerical scale can inflate spread while leaving every actual choice intact.

The archived Wikitext example in [Table 6](https://openreview.net/pdf?id=MdyFYfABEK#page=20) holds length at 256 GPT-2 tokens and K at 500. Falcon moves from first to seventh when Qwen3-Embed replaces GPT-2 Large as evaluator. Llama 3 moves from fifth to first. Those two complete orderings have 16 discordant pairs out of 21, giving Kendall agreement −11/21, consistent with the reported −0.524. The same table shows 38 to 59 decoding configurations per generator. Holding a generator's outputs fixed across evaluators does not balance the decoding menu between generators.

## Three different objections

- [8t7V](https://openreview.net/forum?id=MdyFYfABEK&noteId=TNegN14Tuv) likes the move to selection and concrete reporting advice, asks for paired uncertainty and questions how the preference ranking was built. [Table 11](https://openreview.net/pdf?id=MdyFYfABEK#page=22) gives 4,993 valid judgments over 150 cells, 304/400 consistent upon reversal, and 0.64 split-half reliability. The [ethics statement](https://openreview.net/pdf?id=MdyFYfABEK#page=10) refers to a protocol, but recruitment, allocation, compensation, consent, instructions and the conversion from pairwise choices to ranks remain insufficiently documented. Split-half reliability warns of noise without setting a literal ceiling on agreement with the full sample. The reviewer also suspects AI-generated prose. This is an impression only. The authors disclose AI help with figures, code completion and debugging.
- [A61m](https://openreview.net/forum?id=MdyFYfABEK&noteId=DlhssWT5pD) reports 1,146 archive cells against the 1,175 in [Table 2](https://openreview.net/pdf?id=MdyFYfABEK#page=19), conflicting duplicate keys and failure to recover pooled results. This is a reviewer-reported artifact check. [Appendix B.3](https://openreview.net/pdf?id=MdyFYfABEK#page=20) states the archived example keeps first occurrences and distinguishes its source from the aggregate analysis index. That explains why reconstructing the example cannot validate the headline frequency. Reconcile each missing or conflicting key and release both versions with runnable aggregation. The reviewer also asks whether the implementation normalizes internally before PCA. [Table 1](https://openreview.net/pdf?id=MdyFYfABEK#page=18) groups all retrieval models into the normalized group, coupling family to treatment. [Table 9](https://openreview.net/pdf?id=MdyFYfABEK#page=21) reports two altered treatments without both paired defaults. Check the actual vectors reaching clustering before attributing the difference to normalization.
- [beEY](https://openreview.net/forum?id=MdyFYfABEK&noteId=PITXgopIJ6) questions novelty beyond known evaluator sensitivity and transfer to newer reasoning models. The clean incremental contribution is the decision reversal at fixed outputs, distinct from known changes in raw scores. Its prevalence on current model families is open.

There is no archived reply. The [chair](https://openreview.net/forum?id=MdyFYfABEK&noteId=gidTMl5otH) credits the controlled design while citing novelty, uncertainty, human evaluation, model age and readability.

## Transfer to PTQ

Freeze candidate outputs and rerun only the evaluation choices. Report whether they change the selected checkpoint, how often across conditions, and how much utility is lost on a separate evaluation. [Table 5](https://openreview.net/pdf?id=MdyFYfABEK#page=20) reports 30% first-place agreement across representation pairs and 19% negative correlations against one reference. Those are different denominators. The 2,970 possible comparisons share inputs and evaluators. Avoid counting them as independent replicates. Select an evaluator on one set of human judgments, then estimate the paired difference on fresh data while accounting for shared prompts and raters. The [mean Wikitext gap](https://openreview.net/pdf?id=MdyFYfABEK#page=8) of 0.19 and the [maximum after searching configurations](https://openreview.net/pdf?id=MdyFYfABEK#page=23) answer different questions.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 8t7V](https://openreview.net/forum?id=MdyFYfABEK&noteId=TNegN14Tuv) | 60 | substantive | Checks the ethics statement against reported study details and asks about reliability. The proposed ceiling and AI suspicion lack independent support. |
| [Reviewer A61m](https://openreview.net/forum?id=MdyFYfABEK&noteId=DlhssWT5pD) | 80 | substantive | Reports a separate archive count, conflicting keys and an attempted reconstruction, then questions the executed preprocessing. The archive discrepancy has no author resolution. |
| [Reviewer beEY](https://openreview.net/forum?id=MdyFYfABEK&noteId=PITXgopIJ6) | 50 | mixed | Cites three relevant precedents and identifies an age limitation, but does not test which precedent already demonstrates the selection reversal. |

<!-- checked pages=1-24 reviews=all discussion=all -->
