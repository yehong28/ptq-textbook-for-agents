# Gefen — Optimized Stochastic Optimizer

Coverage | Paper: pp. 1–30, all extracted text including references and appendices A–M. The later Appendix N described in discussion is absent | Reviews: 3/3 | Discussion: 2/2 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · pKRT8nTFj6](https://openreview.net/pdf?id=pKRT8nTFj6) · [Reject](https://openreview.net/forum?id=pKRT8nTFj6&noteId=op4OiYwHhp)

## What the automatic partition buys

Gefen aims to be a drop-in replacement for AdamW under tight training memory. It wants to find useful grouping without the module names and special cases of Adam-mini. [Algorithms 1–3, pp. 5–6](https://openreview.net/pdf?id=pKRT8nTFj6#page=5) choose a period at the first step from peaks in contrast between adjacent blocks' mean log squared gradients, share one second moment per block and reuse the blocks for momentum scaling. Dynamic programming optimizes a fixed eight-bit codebook over the normalized gradient histogram with endpoints at ±1. Exactness applies to that histogram objective [Appendix D, p. 23](https://openreview.net/pdf?id=pKRT8nTFj6#page=23). A change of distribution or optimizer trajectory is outside that guarantee.

[Tables 1–2, p. 7](https://openreview.net/pdf?id=pKRT8nTFj6#page=7) put GPT-2 125M persistent optimizer memory at about 2.01 versus 0.25 times parameter memory. [Qwen3-4B in mixed precision, p. 8](https://openreview.net/pdf?id=pKRT8nTFj6#page=8) gives 14.99 versus 3.75 GiB. The first ratio is about eight, the second four. Neither measures total training memory. Figure 2's gains over Adam-mini include the ability to double microbatch at fixed global batch and sequence length [settings, p. 30](https://openreview.net/pdf?id=pKRT8nTFj6#page=30). Appendix H separately measures optimizer-step time.

## What the reviewers separated

- [gdv1](https://openreview.net/forum?id=pKRT8nTFj6&noteId=z53061m0Rr) valued breadth and portability but asked whether large between-block contrasts ensure low within-block variation, how well the moments track AdamW, why restrict groups to regular intervals, and why reuse them for momentum. The reviewer also wanted readable endpoints, fairer Muon tuning, an explanation of Muon grouping without second moments and the small CNN's higher peak. [Tables 4–5, p. 28](https://openreview.net/pdf?id=pKRT8nTFj6#page=28) confirm a CNN peak of 3.21 versus 3.12 even as persistent memory drops. [Appendix M](https://openreview.net/pdf?id=pKRT8nTFj6#page=30) describes reshaping and a compatibility objective, leaving optimized Muon competitiveness open.
- [yFtq](https://openreview.net/forum?id=pKRT8nTFj6&noteId=J3JY0feVrk) credited the long small-model run and asked for separate arms with each compression disabled. A zero-gradient tensor at initialization can give constant scores and fall back to unit blocks. Frozen groups may also fail after a regime change. [Figures 11–12, p. 24](https://openreview.net/pdf?id=pKRT8nTFj6#page=24) themselves show less obvious periodicity during fine-tuning. A momentum-only Muon demonstration cannot settle full Gefen under that shift.
- [ki2R](https://openreview.net/forum?id=pKRT8nTFj6&noteId=rgKhvUwlCO) drew the decisive distinction between breaking an algorithm and beating a credible alternative. [Appendix C and Figures 9–10, pp. 21–23](https://openreview.net/pdf?id=pKRT8nTFj6#page=21) compare shifted, random and doubled groupings. The stability visualization even counts periods that are multiples of the initial value. What happens with ordinary row boundaries or Adam-mini rules under the **same** first-moment quantizer? The conditional coupling results [§3 and Appendix A](https://openreview.net/pdf?id=pKRT8nTFj6#page=4) also run in the wrong direction for inferring unique boundaries. The reviewer sought longer large-model runs, ordinary versus sharded-init FSDP clarification and compatible low-bit DDP timings [Table 3, p. 25](https://openreview.net/pdf?id=pKRT8nTFj6#page=25).

## The new observation changed the explanation

[gdv1's follow-up](https://openreview.net/forum?id=pKRT8nTFj6&noteId=O6uPz3iBfA) reports large coordinatewise second-moment errors in some layers alongside comparable quality. The [authors' reply](https://openreview.net/forum?id=pKRT8nTFj6&noteId=gBxs7RSqyd) concedes that the theory motivates sharing and does not guarantee recovery. Its useful identity is that a linear moving average of block means equals the block mean of shadow AdamW moments evaluated on **Gefen's own gradients**. That identity holds for arbitrary fixed partitions. It supplies neither evidence for this detector nor equality of preconditioned updates, since averaging and inverse square roots do not commute.

The archived manuscript ends at Appendix M. Figure 16 in Appendix N and the earlier rebuttal referenced in discussion are unavailable here. Both large-model reviewers describe roughly 0.5B tokens on Qwen and 0.8B on Llama. The [chair](https://openreview.net/forum?id=pKRT8nTFj6&noteId=AISVJRCMLP) refers to 10B tokens on 4B models and still finds the horizon and simpler controls insufficient. The surviving response mentions longer runs without those details. Keep those accounts separate.

## Transfer to PTQ

Compare a learned grouping to a feasible default under identical codebooks, scales and total bytes. Then measure both the discarded variation and its effect after the next nonlinear operation. If high distortion and good task performance coexist, the interesting hypothesis becomes which errors matter. Restoring the worst-approximated groups versus random equal-cost groups can test that hypothesis while preserving a useful compression result.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [gdv1](https://openreview.net/forum?id=pKRT8nTFj6&noteId=z53061m0Rr) | 70 | substantive | Separates between-block contrast from within-block homogeneity and prioritizes a mechanism explanation after the reply. |
| [yFtq](https://openreview.net/forum?id=pKRT8nTFj6&noteId=J3JY0feVrk) | 70 | substantive | Uses the zero-gradient initialization case to question the fallback and asks for separate compression controls. |
| [ki2R](https://openreview.net/forum?id=pKRT8nTFj6&noteId=rgKhvUwlCO) | 70 | substantive | Checks the appendix controls against the stronger question of beating a plausible grouping alternative. |

<!-- checked pages=1-30 reviews=all discussion=all -->
