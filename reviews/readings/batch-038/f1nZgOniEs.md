# GraphToken — A General Graph Vocabulary for Text-attributed Graph Foundation Models

Coverage | Paper: pp. 1–22, all extracted text including references, through Appendix A.6.3. Table 3 columns are interleaved. The rebuttal mentioned by the chair is absent from the archive | Reviews: 3/3 | Discussion: 1/1 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · f1nZgOniEs](https://openreview.net/pdf?id=f1nZgOniEs) · [Reject](https://openreview.net/forum?id=f1nZgOniEs&noteId=Tq5MqZp5TW)

## Which evidence isolates a useful graph vocabulary?

GraphToken tries to define discrete recurring identities for small neighborhoods with both text and topology. It samples 32 rooted induced subgraphs per node, with 4, 8 and 20 attempts at sizes two, three and four. A three-layer GIN encodes text features, edges and rooted type. The nearest learned vector replaces the root state [§§4.2–4.4](https://openreview.net/pdf?id=f1nZgOniEs#page=4). A downstream GNN pools the assigned vectors, a Transformer contextualizes them and an LLM receives projected soft tokens [Eqs. 4–7](https://openreview.net/pdf?id=f1nZgOniEs#page=6). These interfaces are plausible. The central evidence needed is the advantage of substituting a shared vector for the continuous root state across held-out graphs.

[Tables 1–2](https://openreview.net/pdf?id=f1nZgOniEs#page=7) cover node classification and link prediction, with Cora accuracy 89.12 for the LLM variant. The [paired-modality ablations](https://openreview.net/pdf?id=f1nZgOniEs#page=18) omit text, omit structure or mismatch text and structure within motif size. That tests useful alignment. The [sampling study](https://openreview.net/pdf?id=f1nZgOniEs#page=9) measures time and output volume. Neither isolates discretization or the effect of the sampler on downstream quality.

## Three ways to audit the evidence

- [3kR2](https://openreview.net/forum?id=f1nZgOniEs&noteId=wLE21Pb569) asks for the loss, codebook size, text encoder, prompt and projector training. Nearest-neighbor lookup in Eq. 3 leaves the learning objective underspecified despite the [reproducibility statement](https://openreview.net/pdf?id=f1nZgOniEs#page=10). The reviewer reports missing training scripts and differences between released attention and Eq. 6. These repository observations are unverified here. The review also identifies related quantized graph encoders, advocates continuous and alternative-sampler controls and checks effect sizes. On arXiv23, GNN and Transformer macro-F1 are 35.21 and 38.06 versus 56.40 for RGLM. Identical GRAVER entries for arXiv and Fitness deserve verification. Most consequentially, the reviewer compares [Table 3](https://openreview.net/pdf?id=f1nZgOniEs#page=8) with the [seven-class Cora task](https://openreview.net/pdf?id=f1nZgOniEs#page=15). Excluding Cora gives reported accuracies no higher than 9.41%, below 14.29% expected for uniform guesses, despite a [supervised target head](https://openreview.net/pdf?id=f1nZgOniEs#page=17). Reddit’s roughly 52% warrants an empirical majority comparison. That number alone does not fall below 50%.
- [3X5V](https://openreview.net/forum?id=f1nZgOniEs&noteId=XlFXOdlRao) values Cora and modality pairing but wants the direct continuous substitute and training protocol. More subtly, the structure-only inputs may have very few distinguishable values. If all node substitutes are identical and the encoder respects rooted isomorphism, the [16 rooted types](https://openreview.net/pdf?id=f1nZgOniEs#page=19) for connected motifs of sizes two to four sharply constrain distinct deterministic encodings. Low occupancy alone then cannot diagnose training collapse. Check the actual substitute features and count distinct inputs first, including any early-terminated singleton.
- [e1LK](https://openreview.net/forum?id=f1nZgOniEs&noteId=33Po3Cwv4M) asks how much survives beyond combining GFT-style quantization with graph patterns, whether masked-input probes confirm what each branch retains and why some source pools contain their targets. S1 includes Cora and S3 includes History. Separate those results from held-out transfer. Broader QA or generation would require new evidence. Eq. 7 already specifies a learned projector, leaving direct use by a language model unestablished.

## What survives

The [chair’s reminder](https://openreview.net/forum?id=f1nZgOniEs&noteId=iZiPrIvzkZ) and [decision rationale](https://openreview.net/forum?id=f1nZgOniEs&noteId=3O1QFTzVzn) describe an author response with extra training details and ablations. No response text is archived. The chair finds the Cora anomaly unresolved. Reproduce the entire held-out path on constant features, class frequencies and a known predictive signal, verify class indexing and the head’s train/test mapping, then compare continuous and quantized embeddings under identical target supervision. Label-free token ranking, a frozen tokenizer and zero target labels for prediction are three separate conditions.

[Authors disclose editing and code-debugging assistance](https://openreview.net/pdf?id=f1nZgOniEs#page=10).

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 3kR2](https://openreview.net/forum?id=f1nZgOniEs&noteId=wLE21Pb569) | 80 | substantive | Reports a line-level repository inspection, identifies repeated cells and reconstructs the chance comparison from the split and head protocol. Repository claims are not independently checked. |
| [Reviewer 3X5V](https://openreview.net/forum?id=f1nZgOniEs&noteId=XlFXOdlRao) | 70 | substantive | Develops a concrete finite-support explanation for low utilization and proposes bypassing quantization. The substitute features are unknown. |
| [Reviewer e1LK](https://openreview.net/forum?id=f1nZgOniEs&noteId=33Po3Cwv4M) | 60 | mixed | Flags source overlap and asks for masking probes. Open-ended tasks extend the stated evaluation and the projector is already specified. |

<!-- checked pages=1-22 reviews=all discussion=all -->
