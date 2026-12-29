# Offline Hidden-State Distillation from Compact Teacher Caches

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 3 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=IlNqX0B95x#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=IlNqX0B95x) · [Chair](https://openreview.net/forum?id=IlNqX0B95x&noteId=r5nHDjGQ7K) · [Accept](https://openreview.net/forum?id=IlNqX0B95x&noteId=GzxlNXehTh)

## Spend saved bytes on an extra source of supervision

A compact cache only needs to support the training objective. The authors estimate cosine distance from a projected difference of normalized states, retaining the teacher norm and using fresh signs per token to prevent coherent errors within the batch (pp. 3–5). At 32× the sketch keeps 96% of the full-state loss gain on Qwen3-1.7B. Removing signs leaves 47%, removing dither leaves 96% (Table 10, p. 18). Page 10 discloses extensive AI assistance including hypotheses, proofs, experiments, interpretation and writing.

Proposition 1 describes a fixed student state independent of fresh signs in the unclipped case. Its vanishing variance bound concerns the loss before quantization. Page 14 clarifies that the projections were seeded by cache microbatch and that the adaptive weight introduces ratio bias. Clipping also matters (p. 17). Keep those qualifications when reading the conclusion’s unbiasedness claim or extrapolating the fitted 1.01 token ratio from two long runs (pp. 7 and 16–17).

[GLMp](https://openreview.net/forum?id=IlNqX0B95x&noteId=Bmu5A36wvH) predicts that mixing in true next-token supervision could erode the gain and asks about matching several depths. A full-state pilot already appears on p. 14. [New tests](https://openreview.net/forum?id=IlNqX0B95x&noteId=4yhsmhEiUt) keep the full-state gain near 0.14–0.16 nat over the tested ground-truth weights. More interestingly, three layers compressed 128× use 90 bytes per token and reach 2.561 loss against 130 bytes and 2.568 for one layer compressed 32×. One seed at 300M tokens warrants testing this trade again. [Recommendation stays positive](https://openreview.net/forum?id=IlNqX0B95x&noteId=exzqig9hJG).

[qJCK](https://openreview.net/forum?id=IlNqX0B95x&noteId=MR3vkqaN0z) asks to cache logits on both sides and stop the online teacher halfway. [Step costs](https://openreview.net/forum?id=IlNqX0B95x&noteId=CturNXp1oL) shrink from 1.54–1.58× to 1.24–1.25× relative to cached logits, versus 1.00–1.01× with the sketch. Four passes reusing cached randomness preserve a roughly 0.002 nat gap. Longer training and pretrained students remain open. [Assessment holds](https://openreview.net/forum?id=IlNqX0B95x&noteId=wypgkryV9F).

[i6tR](https://openreview.net/forum?id=IlNqX0B95x&noteId=lcP6GGgfEB) asks which related objectives and tokenizer changes survive. The [authors](https://openreview.net/forum?id=IlNqX0B95x&noteId=UeEzrLi6rU) separate learned video codes from the mismatched citation’s CKA objective. Normalized squared error retains 97% of the gain, adapted CKA only improves on logits by 0.016 nat even with full states. Contrastive objectives lack this guarantee and different tokenizers need alignment. The fourth teacher is OLMo2. The [chair](https://openreview.net/forum?id=IlNqX0B95x&noteId=r5nHDjGQ7K) values controlled evidence for a combination of familiar components. [Accepted](https://openreview.net/forum?id=IlNqX0B95x&noteId=GzxlNXehTh).

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [qJCK](https://openreview.net/forum?id=IlNqX0B95x&noteId=MR3vkqaN0z) | 60 | substantive | Identifies avoidable online work and asks for repeated exposure. Does not distinguish reuse bias from general data repetition. |
| [GLMp](https://openreview.net/forum?id=IlNqX0B95x&noteId=Bmu5A36wvH) | 70 | substantive | Predicts an interaction with ground truth and prompts a better storage allocation. Overlooks preliminary full-state layer matching. |
| [i6tR](https://openreview.net/forum?id=IlNqX0B95x&noteId=lcP6GGgfEB) | 50 | mixed | Probes transfer across objectives and tokenizers. Misidentifies a citation and one teacher family. |

<!-- checked pages=1-19 reviews=all discussion=all -->
