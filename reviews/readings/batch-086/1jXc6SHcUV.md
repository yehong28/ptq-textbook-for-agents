# QR-Adaptor | Read both sides of an accusation

[Submission](https://openreview.net/pdf?id=1jXc6SHcUV#page=1) · 2026 · 29 extracted pages, four reviews and [one author response](https://openreview.net/forum?id=1jXc6SHcUV&noteId=gxMJ1iLQfF). The authors announce withdrawal. No decision note or chair adjudication is present. This stays outside the rejection denominator. Figure captions and extracted labels are available, plotted values are uncertain.

## The actual choice

An extra bit for the base weight competes with a larger adapter rank for the same memory. [Equations 2–3](https://openreview.net/pdf?id=1jXc6SHcUV#page=3) let the two vary jointly by layer. A task-informed seed feeds a Pareto genetic search and then a Gaussian process selects local trials by expected improvement. The idea is to optimize the trade directly. [Appendix C](https://openreview.net/pdf?id=1jXc6SHcUV#page=18) criticizes residual fitting under a forced projection of the sum back onto a lattice. The forward pass in Eq. 2 keeps two branches. It need never perform that projection. Evaluate both deployment modes before relying on this motivation.

## Four factual disputes

The [authors](https://openreview.net/forum?id=1jXc6SHcUV&noteId=gxMJ1iLQfF) suspect automated reviewing. To test the substance of the protest, compare the four examples with the actual reports. None identifies how any review was produced.

| Dispute | What the paper actually provides | Judgment after reading the objection |
|---|---|---|
| Harder tasks | [Table 2](https://openreview.net/pdf?id=1jXc6SHcUV#page=6) gives GSM8K. [Table 11](https://openreview.net/pdf?id=1jXc6SHcUV#page=25) even separates two scoring conventions. The list in §4.1 omits it. | [Yvtd](https://openreview.net/forum?id=1jXc6SHcUV&noteId=nNFyQ1EmxX) suggests including GSM8K. This is a real miss. Retaining a pretrained ability and learning from adaptation are different outcomes. Compare before and after tuning on the same checkpoint. |
| Heterogeneous ranks | [Table 1](https://openreview.net/pdf?id=1jXc6SHcUV#page=2) and Eq. 2 clearly propose them. [Table 7](https://openreview.net/pdf?id=1jXc6SHcUV#page=22) explicitly says ranks and bits are searched. Table 2 repeats identical proposed rows in two rank blocks. Table 3 labels the block rank 8. Table 5 prints rank 32 beside each proposed row. | [Y89k](https://openreview.net/forum?id=1jXc6SHcUV&noteId=6hcAGwagVL) explicitly questions what the experiments used. Calling the reviewer confused about the baselines does not recover the actual rank vectors. A single machine-readable configuration would help. |
| GP kernel | [Table 6](https://openreview.net/pdf?id=1jXc6SHcUV#page=20) names Matérn 5/2 with automatic relevance determination. [Figure 4](https://openreview.net/pdf?id=1jXc6SHcUV#page=29) labels the kernel RBF. | Y89k asks both which kernel and how it compares (2,32), (4,16) and (8,8). The paper offers two names and leaves the encoding and learned distances unclear. This is a useful question. |
| Stage ablation | [§4.4](https://openreview.net/pdf?id=1jXc6SHcUV#page=9) explicitly drops each stage on WinoGrande. [Appendix J](https://openreview.net/pdf?id=1jXc6SHcUV#page=27) instead varies initialization and search size. | [w8Cb](https://openreview.net/forum?id=1jXc6SHcUV&noteId=0Pcnr3Y27W) misses the removals. The same report asks to vary bits alone versus rank alone. Those controls answer a separate question. A request by Y89k for accuracy after each stage is also distinct from removing a stage and rerunning. |

## What else survives the protest?

[ZBwQ](https://openreview.net/forum?id=1jXc6SHcUV&noteId=H8N64mYk8K) reads [Table 14](https://openreview.net/pdf?id=1jXc6SHcUV#page=28) and questions what a five-by-five search actually resolves. An exponential space alone says little about usable solutions. Try equal numbers of measured evaluations under random search and the full pipeline. For each, estimate the distribution of final task quality at fixed memory on untouched examples. Within the winner, exchange a rank increment for extra base bits at equal cost. This directly tests the suggested substitution.

w8Cb finds mutual information in [Eq. 4](https://openreview.net/pdf?id=1jXc6SHcUV#page=4) and Fisher magnitude in Table 6. The latter uses 1,024 C4 examples, a population of 20, uniform crossover and per-layer resampling. [Page 7](https://openreview.net/pdf?id=1jXc6SHcUV#page=7) uses five members and one offspring per iteration. [Page 5](https://openreview.net/pdf?id=1jXc6SHcUV#page=5) instead describes simulated binary crossover and polynomial mutation. Table 13 compares gradient norm with relative entropy. These alternatives leave the fitted pipeline unresolved. At 8–9 minutes per evaluation, 100 distinct serial evaluations would already cost 800–900 minutes against [Table 4](https://openreview.net/pdf?id=1jXc6SHcUV#page=8)'s 445–495 total. Distinct evaluations, reuse and parallelism need an actual log. This arithmetic is conditional.

**Our check on the initialization.** In [Algorithm 3](https://openreview.net/pdf?id=1jXc6SHcUV#page=21), the normalized importance shares sum to one. With the Table 6 menus, their indices before optional budget repair are floor(2p) for bits and floor(32p) for rank. Any layer below half the importance gets two bits. Eight bits require the entire mass. At equal importance across 32 layers, every layer receives two bits and rank two. Across 40 layers every layer receives two bits and rank zero. A change of score that never crosses a threshold cannot change the seed. Print the seed and count changed assignments before debating which score to estimate.

**Our check on the headline.** Averaging the eight displayed scores in Table 2 gives 69.726 at 3.625 bits, consistent with the table's 69.73 and inconsistent with the prose's 69.37. The rank-eight 16-bit LoRA row averages 69.95. The proposed 70.67 uses 5.45 bits. That is 36.25% more raw weight bits than four, before metadata and adapters. Matching bits on [Llama 2-13B](https://openreview.net/pdf?id=1jXc6SHcUV#page=25) leaves a useful 70.76 versus 69.98 and 69.77, but implementation costs and uncertainty are still open. [Table 12](https://openreview.net/pdf?id=1jXc6SHcUV#page=26) prints 0.53 for the 3.625-bit GSM8K entry versus 54.12 in Table 2. Reconcile units and runs first.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ZBwQ](https://openreview.net/forum?id=1jXc6SHcUV&noteId=H8N64mYk8K) | 60 | substantive | Connects a small search budget to seed stability and asks what causes a layer to favor precision over rank. Infers difficulty largely from space size. |
| [w8Cb](https://openreview.net/forum?id=1jXc6SHcUV&noteId=0Pcnr3Y27W) | 70 | substantive | Cross-checks the conflicting initialization criteria and distinguishes memory phases. Misses a stage-removal experiment. No follow-up tests the contradictions. |
| [Yvtd](https://openreview.net/forum?id=1jXc6SHcUV&noteId=nNFyQ1EmxX) | 50 | mixed | Proposes combining two baselines and separating retention from adaptation. Overlooks GSM8K, high-rank comparisons and search timings. Neither the errors nor the authors’ objection establishes authorship. |
| [Y89k](https://openreview.net/forum?id=1jXc6SHcUV&noteId=6hcAGwagVL) | 70 | substantive | Compares rank labels across three tables and proposes specific bit and rank pairs to interrogate the kernel. Overstates the evidence of uniform allocation. |

<!-- checked pages=1-29 reviews=all discussion=all -->
