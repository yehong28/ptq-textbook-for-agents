# Q-WAM — 4-Bit Quantization of World Action Models with Action-Subspace Protection

Coverage | Paper: pp. 1–22, all extracted text including references and appendices. Revised experiments survive in summary notes | Reviews: 3/3 | Discussion: 6/6 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Ixqm6k0cVW](https://openreview.net/pdf?id=Ixqm6k0cVW) · [Reject](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=UexQgYEMAj)

## Which action-sensitive directions deserve 16 bits?

A diffusion policy can round a large activation harmlessly or misplace a gripper with a much smaller error. [Equations 4–9, pp. 4–6](https://openreview.net/pdf?id=Ixqm6k0cVW#page=4) differentiate the final action chunk through the denoiser, average Jacobian Gram matrices across token-step sites and estimate them with random output probes. After smoothing and rotation, Q-WAM protects the top 32 activation directions in a 16-bit branch, deflates both activations and weights and runs the complement in W4A4. Summed traces direct protection to the action expert in the two split models. On Fast-WAM the score correlates 0.95 with damage from quantizing one layer at a time versus 0.04 for local input error.

[Tables 1–4, pp. 7–9](https://openreview.net/pdf?id=Ixqm6k0cVW#page=7) support a practical package. Success is within 1.03 points of bf16 across three simulation averages. On physical robots, gains of 12.8 and 17.6 points over SVDQuant still leave gaps of 8.8 and 7.2 to bf16. The ImageWAM advantage over SVDQuant is 22 successes across 125 trials, of which 14 come from cube stacking. Smoothing and rotation alone already lift ImageWAM from 20.65% to 87.42%. ASP adds another 5.55 points and 0.08 bits per weight. [Table 6, p. 19](https://openreview.net/pdf?id=Ixqm6k0cVW#page=19) gives 92.68 for original seed 42 against 92.97 in Table 1. The discrepancy is small but the two should remain separate.

## Three reviewers asked for the same controlled swap

- [ctjZ](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=8BQ18DM5NX) valued the action correlation and favorable storage. Adding the entire branch, stacking SVDQuant on ASP [Table 5, p. 18](https://openreview.net/pdf?id=Ixqm6k0cVW#page=18) and scoring random directions under the proposed metric all miss a closed-loop test changing only the basis. The reviewer also supplied a counterexample to the probe argument [Appendix A.4, p. 15](https://openreview.net/pdf?id=Ixqm6k0cVW#page=15). Concentrate all sensitivity in one example and one token-step. Arbitrarily many zero blocks leave estimated rank at most P, here 12, short of 32. [The authors](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=1kG8eRjxpd) report an added assumption, block diagnostics and overlap 0.990 at 12 probes versus 0.995 at 48. This is encouraging empirical stability. The detailed assumption and protocol are absent here.
- [TXNp](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=WTK15huu17) asked if full unrolling earns its cost, whether the basis transfers and how ASP compares with plain W4A4. [The reply](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=HXJzRaKIXv) says a single-step estimate matches closed-loop success and lowers Fast-WAM calibration from 12.2 to 5.2 H100 GPU-hours. A 25-task calibration stays within 0.7 points of the original on 25 unseen tasks. [TXNp held the rating](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=fYjMoTBdsN) on novelty. [The authors](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=rMyLlq7yqX) distinguished dense activation directions from prior weight-based approaches.
- [D7vG](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=4IBtbzke7X) asked for matched alternatives, peak memory, latency and the cost of about 130,000 backward passes. [The follow-up](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=QY6TqocZFw) and [joint author report](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=tPokLmiTae) give the crucial scope change. Block speedups of 1.06–1.56× become roughly bf16 speed end to end, with 1.8–2.9× lower peak memory. ASP costs 4.5–8.9% latency versus unprotected W4A4. Under fixed rank, preprocessing, layers and kernels, random directions reportedly lose 2.6–9.2 points and sensitive individual channels lose 2.2–7.2. These figures come from archived summaries of revised experiments.

## What still distinguishes the idea?

The [chair](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=4LVSXsPVGI) credited direction choice while questioning the advance over closely matched prior variants. Put a weight-SVD basis and a local activation-derived basis in exactly this branch, matching preprocessing and export. Cross the best cheap alternative with single-step and full-process sensitivity. If they tie, retain the efficient branch and drop the claim that unrolling is essential.

One implementation check belongs in every sensitivity audit. [Appendix A.5 and the preceding attribution note, p. 16](https://openreview.net/pdf?id=Ixqm6k0cVW#page=16) disclose that a shared input to query, key and value projections originally credited every consumer with the sum of gradients. Clone each consumer input, recompute scores and test a path known to be disconnected. Eight final-block video layers provide such a zero in Figure 8.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ctjZ](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=8BQ18DM5NX) | 60 | substantive | Distinguishes evidence on adding the branch from attribution to the selected directions. No independent rerun. |
| [TXNp](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=WTK15huu17) | 70 | substantive | Requests shorter unrolling and plain quantization and revisits what is new after the one-step evidence. |
| [D7vG](https://openreview.net/forum?id=Ixqm6k0cVW&noteId=4IBtbzke7X) | 70 | substantive | Prices the backward passes and requests a matched latency and peak-memory comparison. The calibration burden is checkable. |

<!-- checked pages=1-22 reviews=all discussion=all -->
