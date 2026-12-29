# Decodable But Not Detachable — Training Data Granularity Determines Parametric Modularity in Large Language Models

Coverage | Paper: pp. 1–16 of 16 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=aJHDXSNKV8#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=aJHDXSNKV8) · [Chair](https://openreview.net/forum?id=aJHDXSNKV8&noteId=tAQ18xGrhK) · [Reject](https://openreview.net/forum?id=aJHDXSNKV8&noteId=jUHIIvv3VU)

## One row can overturn a negative result

The authors ask whether a domain can be decoded from activations yet lack a small set of neurons whose removal selectively harms that domain. Across Qwen, Llama and Mistral they score each feed-forward neuron by its share of mean activation magnitude in each of four domains. They exclude the top 0.1% by global mean from selection and mask the highest-ranked 2% per domain. Damage is measured relative to a random mask of the same size (pp. 3–4). The headline threshold of 60% share is a separate descriptive statistic. A population can fall below that threshold and still be selected and causally important.

[4iAi](https://openreview.net/forum?id=aJHDXSNKV8&noteId=cxgwhKp9Nj) finds precisely the row worth checking. No subject neuron passes 60%, yet Figure 6 (p. 13) gives biomedical diagonal entries of 0.135, 0.189 and 0.189, with every other entry in those rows at most 0.031 in absolute value. The broad disruption from masking elementary science can obscure this specificity in a matrix average. The reviewer requests underlying accuracies and uncertainty across examples and random masks. Appendix E reports a single random draw per experiment. Even the item denominator needs checking. Table 4 gives 1,017 while the listed counts sum to 1,050. The discrepancy and the row call for verification before accepting either a universal null or a dedicated biomedical module.

## Which intervention was actually performed?

[68aW](https://openreview.net/forum?id=aJHDXSNKV8&noteId=MUvnkkmqFd) cites missing work on critical neurons, asks for alternative attribution methods and points out that scale changes with family, corpus and tokenizer. The stronger objection concerns the title. Question-only activations and multiple-choice accuracy are compared with 512-token passages and next-token loss. Masking established models intervenes on neurons. The authors never change training granularity. A matched training study varying lexical overlap while keeping tasks and evaluation fixed would test the proposed origin.

[PdZm](https://openreview.net/forum?id=aJHDXSNKV8&noteId=ggwRx7jas7) asks what scientific use selective necessity has, which methodological steps are new and what would establish formation. One possible use is compression. But §4.6 reports no changed weights under either selective INT4 condition. More fundamentally, the union of four top-2% sets cannot occupy more than 8% of neurons under Eq. 3. The reported 12–21% density needs a different mask definition or denominator. Group size and neuron ordering could change eligibility.

## Retain the cross-domain test

Figure 2 supports targeted language damage. Table 1 shows that masking code-selected neurons costs 16–24 accuracy points relative to random masking on 150 GSM8K items, a different task. Mistral’s partial recovery under chain-of-thought prompting cannot decompose this population into two functions, especially with a negative recovery fraction on Llama (p. 7). Also reconcile the 94% concentration claim on p. 2 with the 72% average in §4.3.

The [chair](https://openreview.net/forum?id=aJHDXSNKV8&noteId=tAQ18xGrhK) reports concessions and additional experiments, including scaling evidence, while recommending rejection. Neither archived note source contains the rebuttal. The chair mentions possible AI-generated reviews without identifying them. PdZm speculates about AI generation of the paper. Page 10 discloses drafting and editing assistance. None of these statements establishes who drove a particular review.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [4iAi](https://openreview.net/forum?id=aJHDXSNKV8&noteId=cxgwhKp9Nj) | 70 | substantive | Checks a specific appendix row across three models and requests uncertainty over both items and masks. The pattern alone cannot establish a module. |
| [68aW](https://openreview.net/forum?id=aJHDXSNKV8&noteId=MUvnkkmqFd) | 60 | substantive | Proposes controlling training granularity independently of task and checking within-family scaling. The proposed controls remain unverified. |
| [PdZm](https://openreview.net/forum?id=aJHDXSNKV8&noteId=ggwRx7jas7) | 50 | mixed | Separates the training story from the intervention and presses for a motivating use. Speculation about AI drafting provides no test of the findings. |

<!-- checked pages=1-16 reviews=all discussion=all -->
