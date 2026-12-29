# Beyond Proxy Metrics: A New Evaluation Framework for LLM Compression by Directly Measuring Generative Faithfulness
Coverage | Paper: archived extracted text pp. 1–17 of 17 including appendices. Figure images and separate revisions excluded | Reviews: 4/4 | Discussion: all archived notes including 0 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=4M5XbJP3wL) · ICLR 2026 · [Rejected](https://openreview.net/forum?id=4M5XbJP3wL&noteId=rhoQjUppjI)

## What happens after the first wrong token?

Compression can preserve quiz scores and change open-ended generation substantially. [Sections 3.1–3.2, pp. 5–6](https://openreview.net/pdf?id=4M5XbJP3wL#page=5) construct a ShareGPT evaluation, labeled by DeepSeek R1, with about 100 prompts per named domain and about 20 per long-context tier. For each prompt the original model generates a reference. Given each reference prefix the compressed model predicts its most likely next token. Conditional Generation Accuracy (CGA) averages exact matches within each response and then equally across prompts. This is a useful measure of local agreement along the original trajectory. It discards the compressed model’s own history after a disagreement and ignores all changes to probabilities that preserve the winning token.

[Table 1](https://openreview.net/pdf?id=4M5XbJP3wL#page=5) gives a concrete motivation. On Qwen2.5-7B-Instruct, SnapKV’s WikiText-2 perplexity is 15.57 versus the baseline’s 15.99, yet its CGA is .538 and the judge score .031. AWQ and Sage both score .718 on MMLU while CGA separates them at .916 and .987. These are useful diagnostic contrasts. The proposed validation against preference needs qualification.

- [Figure 3 and §4.1](https://openreview.net/pdf?id=4M5XbJP3wL#page=6) report Pearson .910 and Kendall .822 against a DeepSeek R1 pairwise judge. From the ten displayed Table 1 pairs including the baseline, I obtain approximately .968 and .956, with only SparseGPT and Wanda inverted. Removing the baseline gives Pearson .964. The data or aggregation underlying the figure need clarification. Table 2 also lists different CGA averages, including .8200 for Wanda versus .737 in Table 1.
- The model-size and length claims in [§§4.2–4.4](https://openreview.net/pdf?id=4M5XbJP3wL#page=8) need the [actual 14B and 32B rows](https://openreview.net/pdf?id=4M5XbJP3wL#page=16). For 32B GPTQ, the 8K, 16K and 24K scores are .95118, .95538 and .98237. They increase despite the blanket decline attributed to INT4. SparseGPT lacks 32B results. Separate prompt pools give length and content a chance to move together.

## What the reviewers would change

[xYyX](https://openreview.net/forum?id=4M5XbJP3wL&noteId=5iJvxJXUBT) identifies [earlier divergent-token work](https://openreview.net/forum?id=AXZLtGlLlBwX) and asks why a disagreement fraction should replace the first divergence position. Treat the priority claim as a reviewer citation pending direct comparison of decoding and aggregation conventions. The report also rejects inferring human preference without a user study.

[HUs6](https://openreview.net/forum?id=4M5XbJP3wL&noteId=gtpHlGcEls) asks how to evaluate without the reference model, reproduce golden responses, price their generation, test judge dependence and extend to other families and 100K contexts. A reusable fixed reference set would make the score conditional on a documented decoder and lower repeated cost. [Page 10](https://openreview.net/pdf?id=4M5XbJP3wL#page=10) reports manual cleanup, libraries and A100 hardware. Selection rules, exact sample counts, per-method settings, inference budget and judge sensitivity remain hard to recover from the manuscript.

[ZRvN](https://openreview.net/forum?id=4M5XbJP3wL&noteId=PKmXdVyewK) supplies opposing failure cases. A one-token wrong conclusion can retain high overlap. A good alternative answer can lose it. A judge rewarding similar wording would reinforce the same bias. The reviewer also asks whether top-10% attention retains all keys and computes all query–key scores before selection. [Section 2](https://openreview.net/pdf?id=4M5XbJP3wL#page=3) presents true-score selection as a reference. Its high CGA alone buys no demonstrated latency or memory gain. Compare methods at fixed measured savings.

[mdHr](https://openreview.net/forum?id=4M5XbJP3wL&noteId=AXC5feRsJu) isolates a further bias. Teacher forcing restores the context used to choose sparse attention and may hide repetition after a mistake. The [case-study descriptions](https://openreview.net/pdf?id=4M5XbJP3wL#page=13) discuss loops and incoherence but provide no estimate of their frequency conditional on earlier divergence.

There is no archived author reply. The [chair](https://openreview.net/forum?id=4M5XbJP3wL&noteId=bKeX1GHc4h) retained priority, construct validity, judge, expense and efficiency concerns. **Keep CGA as one diagnostic.** On the same prompts log the first divergence, branch from that prefix with each model’s token, and score subsequent repetition, completion and factual correctness under free generation. Compare matched memory or latency targets. This distinguishes a locally different decision that recovers from a small change that destroys the answer. [Appendix A](https://openreview.net/pdf?id=4M5XbJP3wL#page=13) discloses language editing by LLM, separate from R1’s research roles.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [xYyX](https://openreview.net/forum?id=4M5XbJP3wL&noteId=5iJvxJXUBT) | 70 | substantive | Provides a precise prior-work lead and identifies a competing first-divergence metric. Exact equivalence needs checking. |
| [HUs6](https://openreview.net/forum?id=4M5XbJP3wL&noteId=gtpHlGcEls) | 60 | substantive | Questions reference availability and nondeterminism and requests compression settings. Counting reference generation as a single forward pass understates autoregressive cost. |
| [ZRvN](https://openreview.net/forum?id=4M5XbJP3wL&noteId=PKmXdVyewK) | 70 | substantive | Connects possible judge bias to lexical agreement and reasons through the hidden cost of score selection. The implementation remains a question. |
| [mdHr](https://openreview.net/forum?id=4M5XbJP3wL&noteId=AXC5feRsJu) | 60 | substantive | Identifies a method-specific interaction between teacher forcing and sparse attention selection. No estimate of the resulting bias is supplied. |

<!-- checked pages=1-17 reviews=all discussion=all -->
