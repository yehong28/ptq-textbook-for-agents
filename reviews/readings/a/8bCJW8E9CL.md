# ReplaySSM and the cost of updating state every step

Coverage | Paper: pp. 1–33 of 33 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 5 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=8bCJW8E9CL#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=8bCJW8E9CL) · [Chair](https://openreview.net/forum?id=8bCJW8E9CL&noteId=wrGFwI6prM) · [Reject](https://openreview.net/forum?id=8bCJW8E9CL&noteId=c426kck0qW)

## Why change the representation?

A fixed-size recurrent state can still dominate memory traffic. Equation 4 and Algorithms 1–3 (pp. 4–6) retain a checkpoint plus a bounded input history. A typical step reads the checkpoint and appends an input. Only a flush writes a new checkpoint. For speculative verification the model computes outputs directly, commits accepted inputs by moving a pointer and leaves rejected inputs outside the valid prefix.

The same separation lets output computation read a low-precision copy while the next checkpoint is computed from a higher-precision copy. For Gated DeltaNet the buffered corrections themselves depend on state, so the authors keep original values and recompute those corrections at flush (§6, p. 7). This removes direct feedback of read-copy rounding. Approximate outputs and higher-precision rounding remain. Table 2 (p. 9) reduces mean GPQA-Diamond loss from 13.05 points with shared NVFP4 to 2.36 with NVFP4 reads and FP16 stochastic recurrence. The main throughput tests use FP32 states, and Appendix F.1 (p. 24) distinguishes emulated precision experiments from separate latency kernels.

## What the reviews tested

* [MhgH](https://openreview.net/forum?id=8bCJW8E9CL&noteId=ojoajbWKEM) questioned novelty versus prior speculative replay, requested Q-Mamba and challenged the fixed window. Direct prior comparisons already appear in Appendices A–B. At batch 256 Table 3 (p. 15) measures 1.18–1.28 GB per layer on a nonflush step against 3.22–3.35 for tuned STree on a single chain. The [reply](https://openreview.net/forum?id=8bCJW8E9CL&noteId=xakG6QXeHG) tests Q-Mamba's scaling format without its training stage and finds INT4 feedback diverges beyond 8K while separated reads stay usable to 128K. The reported window optimum of 16 at batch 256 leaves a batch-by-window sweep open.
* [pUp3](https://openreview.net/forum?id=8bCJW8E9CL&noteId=2KtARINgdN) distinguished concurrent periodic checkpointing, snapshot capacity and tensor parallelism. The [algorithm comparison](https://openreview.net/forum?id=8bCJW8E9CL&noteId=vbWlswDdi3) emphasizes speculative verification and delta-rule support. Equal-batch kernel gains show more than increased capacity. [Parallelism tests](https://openreview.net/forum?id=8bCJW8E9CL&noteId=Yh5yzjD4LJ) scale approximately with batch divided by parallel degree for the isolated kernel. Full-model communication remains unmeasured there. [pUp3 remained positive](https://openreview.net/forum?id=8bCJW8E9CL&noteId=ES4LUBc5Bt).
* [eKkR](https://openreview.net/forum?id=8bCJW8E9CL&noteId=bxZy5iwybb) asked where hardware and growing attention traffic erase gains. The [traffic calculation](https://openreview.net/forum?id=8bCJW8E9CL&noteId=55smK2ICOJ) equates 320 MiB of conventional state traffic with 4 KiB per context token at 81,920 tokens for one Nemotron configuration. That is a byte crossover. The [hardware reply](https://openreview.net/forum?id=8bCJW8E9CL&noteId=xZ7r4tiRvq) reasons from arithmetic intensity and two GPUs. [eKkR accepted the clarification](https://openreview.net/forum?id=8bCJW8E9CL&noteId=JunJYiOkRa).

## Why the chair still rejected

The [chair](https://openreview.net/forum?id=8bCJW8E9CL&noteId=wrGFwI6prM) valued breadth of speedup differently. Table 6 (p. 24) gives 0.96–0.99× at batch one and 1.20–1.47× at 256. Keep those endpoints separate from the error-control result. A workload distribution over context length and simultaneous requests would quantify who actually benefits even if every local mechanism works.

## What the supplement changes

Only generation rounds the recurrent state (§F.4.1, p. 27). Even a 128K prompt on RULER leads to at most five flushes with these short answers, and every system stays within 0.3 points of FP32 (Table 13, pp. 31–32). On Nemotron Super GPQA, shared NVFP4 reaches the length limit 20.7% of the time versus 5.7% for FP32. Among pairs where both finish, the loss shrinks to 2.8 points. This selected subset cannot recover the missing outcomes. Binning by a prior FP32 run’s generation length (§F.4.7, p. 33) avoids letting a damaged model’s own verbosity define the difficulty bins.

The manuscript’s claim on p. 31 that GPQA has the largest drop on every model is too broad. Table 12 lists a 41.7-point Math-L5 loss versus 31.3 on GPQA for Nano with shared NVFP4. Keep the distinction between prompt length and accumulated decode updates even if that benchmark ordering fails.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [MhgH](https://openreview.net/forum?id=8bCJW8E9CL&noteId=ojoajbWKEM) | 50 | mixed | The fixed window is a real assumption. Some requested prior comparisons already appear in the appendix. |
| [pUp3](https://openreview.net/forum?id=8bCJW8E9CL&noteId=2KtARINgdN) | 60 | substantive | Distinguishes concurrent checkpointing from replay and asks about distributed execution. The final acknowledgment is brief. |
| [eKkR](https://openreview.net/forum?id=8bCJW8E9CL&noteId=bxZy5iwybb) | 60 | substantive | Asks when growing attention traffic removes the advantage, then accepts the additional results without a detailed derivation. |

<!-- checked pages=1-33 reviews=all discussion=all -->
