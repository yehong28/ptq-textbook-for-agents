# Narrow Transformer — Mono-lingual Code SLM for Desktop

Coverage | Paper: pp. 1–8 of 8 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=ech9J3xl9X#page=1) · [ICLR 2025 discussion](https://openreview.net/forum?id=ech9J3xl9X) · [Chair](https://openreview.net/forum?id=ech9J3xl9X&noteId=GX5FGjZgr5) · [Reject](https://openreview.net/forum?id=ech9J3xl9X&noteId=Er0OSDdZ5s)

## Two Java tasks, two answers

The authors want a small model that a developer can run locally. Continuing StarCoderBase-1.1B on roughly 22 billion Java tokens drawn from its own pretraining corpus preserves the original data source, an explicit project constraint (§3). The architecture and tokenizer stay unchanged. The training recipe includes five passes with and without a fill-in-the-middle objective and a further pass for the mixed objective (§4.3). The six A100s in §4.5 concern training.

Table 2 (p. 4) offers the most revealing comparison. Under next-token training alone, Java generation reaches 19.6 pass@1 but exact single-line infilling falls to 0.01. With infilling on half the training examples the scores are 18.9 and 0.67. After additional training Tables 3–4 give 20.2 and 0.67 against the original model's 14.2 and 0.71. Calling specialization an improvement depends on whether developers usually generate a function or fill a gap in existing code. Report both on the same validation schedule, with variation across checkpoints and tasks.

[NJgP](https://openreview.net/forum?id=ech9J3xl9X&noteId=UhqbguhUkR) asks what narrowness means and whether gains justify lost multilingual scope. The introduction defines specialization by training data, distinct from shrinking the architecture. The claim of little change overlooks the six-point uncompressed generation gain. Cross-language loss remains unknown. [YFW9](https://openreview.net/forum?id=ech9J3xl9X&noteId=9yegRnmSBd) suggests a Java-only model from scratch to estimate the value of inherited multilingual knowledge. A different control isolates the Java continuation itself. Give the same base model the same number of additional tokens with the original multilingual mix and identical infilling frequency.

## Follow the checkpoint to the desktop

[7phg](https://openreview.net/forum?id=ech9J3xl9X&noteId=LfqibaTJhO) catches a mismatch between the models offered and those tested. Section 4.4 describes downloadable GGUF files. Page 6 derives the accuracy numbers using four- and eight-bit loading flags in an evaluation harness. The reviewer's proposed backend details would need confirmation from the actual configuration. There is no demonstrated equivalence to the distributed files. Table 5 pairs 0.76 GB with 15.1 pass@1 at four bits, a gain of just 0.9 over the uncompressed base. At eight bits the score is 17.7. The small advantage over the 3B baseline disappears at both settings.

Measure both tasks on each delivered file, beside the base exported with identical settings. Include peak resident memory and time to first useful completion in a representative editor session. That answers the desktop question more directly than 7phg's proposed architectural change.

[2sSg](https://openreview.net/forum?id=ech9J3xl9X&noteId=5SglA23aHM) recognizes the infilling comparison but asks for stronger peers and the missing user-study results. The leaderboard list on p. 5 and general statement of positive feedback on p. 6 provide neither matched runs nor a study protocol. The [chair](https://openreview.net/forum?id=ech9J3xl9X&noteId=GX5FGjZgr5) quotes this review's summary and reports unanimous rejection with no rebuttal. The useful observation is conditional loss of an existing skill during continued training, worth retesting across languages and export formats.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [YFW9](https://openreview.net/forum?id=ech9J3xl9X&noteId=9yegRnmSBd) | 60 | substantive | Connects desktop needs to evaluation and proposes an alternative initialization. Its training budget and data exposure need definition. |
| [2sSg](https://openreview.net/forum?id=ech9J3xl9X&noteId=5SglA23aHM) | 60 | substantive | Separates the two performance trends and asks for evidence behind the reported user study. Does little to isolate the effect of continued training. |
| [NJgP](https://openreview.net/forum?id=ech9J3xl9X&noteId=UhqbguhUkR) | 50 | mixed | Raises a valid cross-language question but overlooks the working definition and understates the generation change. Page count contributes little. |
| [7phg](https://openreview.net/forum?id=ech9J3xl9X&noteId=LfqibaTJhO) | 70 | substantive | Cross-checks the claimed export format against the actual evaluation flags. The exact backend is inferred and the proposed alternative architecture remains speculative. |

<!-- checked pages=1-8 reviews=all discussion=all -->
