# ZipperQuant — Bit-Based Inlier–Outlier Disaggregation for 4-Bit LLMs on GPU–CPU

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 5/5 | Discussion: all 15 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=eHb35nP5zC#page=1) · [ICLR 2026 discussion](https://openreview.net/forum?id=eHb35nP5zC) · [Chair](https://openreview.net/forum?id=eHb35nP5zC&noteId=tJg1bwLOm8) · [Reject](https://openreview.net/forum?id=eHb35nP5zC&noteId=jAMSY7yTWn)

## How many bits does the system use?

ZipperQuant aims to keep a dense GPU INT4 kernel busy while a CPU handles infrequent large weight contributions. Channel scaling shifts difficulty from activations to weights. Each six-bit weight code then splits into four low bits and two high bits. The CPU builds lookup tables of activation sums and applies the sparse high planes while the GPU computes dense low-bit products (§4, Appendix E.1). The extra branch uses higher-precision activations. On Llama 3 8B this recovers a six-task mean of 67.6 compared with 45.1 without smoothing and 37.8 with smoothing alone (Table 4). The full-precision reference is 74.2. Table 3 prints 62.7 against six scores that average 74.15, consistent with Tables 4 and 5 after rounding.

## Three claims with different tests

[kTRi](https://openreview.net/forum?id=eHb35nP5zC&noteId=gU16xcQrK0) asks how to count the extra weight bits and where the prior hybrid comparison is. [The answer](https://openreview.net/forum?id=eHb35nP5zC&noteId=bwwLtLQCJ7) fixes GPU precision and compares GPU systems. That leaves total memory, host occupancy and value-based offload open. [ehPS](https://openreview.net/forum?id=eHb35nP5zC&noteId=p8T1jCxkEn) presses on mixed precision, native FP6, communication and [sparsity](https://openreview.net/forum?id=eHb35nP5zC&noteId=tGxMgKiSbj). The [two paths](https://openreview.net/forum?id=eHb35nP5zC&noteId=lntOEBu3Em) explain why even W6A4 is shorthand. [After smoothing search](https://openreview.net/forum?id=eHb35nP5zC&noteId=GyoFbmG9Be), the authors report 71.76 against QServe's 71.55, a separate result from Table 4. [The added throughput comparison](https://openreview.net/forum?id=eHb35nP5zC&noteId=L6k03Xbafn) favors QServe at all four batch sizes, 1,015.2 versus 817.9 tokens/s at batch eight. Native FP6 remains hypothetical.

[xBns](https://openreview.net/forum?id=eHb35nP5zC&noteId=M4eszWvYrg) challenges the [SpinQuant configuration and FlatQuant comparison](https://openreview.net/forum?id=eHb35nP5zC&noteId=cz7MeFEVUl). Adding Zipper to SpinQuant without the online Hadamard raises accuracy from 65.5 to 69.1 (Table 3). That supports [complementarity](https://openreview.net/forum?id=eHb35nP5zC&noteId=YypAyNxVVh) without isolating the benefit over full SpinQuant at matched latency. [PfpY](https://openreview.net/forum?id=eHb35nP5zC&noteId=ra3K2QrMiL) distinguishes inherited smoothing from the [new execution rule](https://openreview.net/forum?id=eHb35nP5zC&noteId=ejQcclcp6x) and asks how portable it is. The [L20 server test](https://openreview.net/forum?id=eHb35nP5zC&noteId=rVTdMNUECk) in Table 7 expands coverage, though both setups use Xeons and AVX2.

[QWVN](https://openreview.net/forum?id=eHb35nP5zC&noteId=TDrZOj2ikK) works from the [proof notation](https://openreview.net/forum?id=eHb35nP5zC&noteId=MfeQ6pIdKW) to the [actual arithmetic](https://openreview.net/forum?id=eHb35nP5zC&noteId=YEsOnKttYw). The shared scale follows from slicing one code. But dividing a signed low part of −1 by two gives −0.5, unrepresentable in INT4. Doubling the scale cannot recover a discarded bit. Further, moving 16 between branches preserves the integer sum, yet changes the product when one branch uses quantized activations. Check reconstructed outputs for every code with unequal activation precisions before carrying Appendix B.4's bound into the kernel.

## Duration differs from overlap

QWVN also elicits [layer timings](https://openreview.net/forum?id=eHb35nP5zC&noteId=VTi4SQ8N4A), [sparsity sensitivity](https://openreview.net/forum?id=eHb35nP5zC&noteId=PaIp9fSl9Y) and a [second platform](https://openreview.net/forum?id=eHb35nP5zC&noteId=rDdOTzOiz4). Moving from 99.5% to 90% sparsity raises down-projection lookup time from 90.9 to 249 µs. At batch one the GPU and CPU paths total 293 and 295 µs respectively (Table 8). Similar durations permit efficient overlap. Only a synchronized trace would show how much occurred. The [chair](https://openreview.net/forum?id=eHb35nP5zC&noteId=tJg1bwLOm8) sustains this concern, though the initial inventory of missing comparisons predates the [revisions](https://openreview.net/forum?id=eHb35nP5zC&noteId=HxudJA3GWI). Appendix A discloses author LLM use for editorial assistance.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [ehPS](https://openreview.net/forum?id=eHb35nP5zC&noteId=p8T1jCxkEn) | 70 | substantive | Identifies competing allocations of precision and requests the comparison that changes the speed ranking. The summary reverses the locations of the two planes. |
| [xBns](https://openreview.net/forum?id=eHb35nP5zC&noteId=M4eszWvYrg) | 60 | mixed | Identifies the missing Hadamard variant. The citation-year objection overlooks the conference publication. |
| [PfpY](https://openreview.net/forum?id=eHb35nP5zC&noteId=ra3K2QrMiL) | 60 | substantive | Separates the algorithmic contribution from runtime optimization and specifies hardware axes. The proposed systems vary along several axes at once. |
| [kTRi](https://openreview.net/forum?id=eHb35nP5zC&noteId=gU16xcQrK0) | 50 | substantive | Two brief questions expose separate budget and comparator gaps. Little evidence of how the reviewer evaluated the rest. |
| [QWVN](https://openreview.net/forum?id=eHb35nP5zC&noteId=TDrZOj2ikK) | 70 | substantive | Traces the signs and scales from proof to implementation and anticipates feedforward costs. The initial assessment accepts the accuracy comparison at face value. |

<!-- checked pages=1-20 reviews=all discussion=all -->
