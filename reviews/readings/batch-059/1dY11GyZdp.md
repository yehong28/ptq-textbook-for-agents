# Signed-Binarization: Unlocking Efficiency Through Repetition-Sparsity Trade-Off
Coverage | Paper: archived extracted text pp. 1–17 of 17 including appendices. Figure images and separate revisions excluded | Reviews: 3/3 | Discussion: all archived notes including 8 author responses, 0 other comments, 1 chair report and 1 decision

[Manuscript](https://openreview.net/pdf?id=1dY11GyZdp) · ICLR 2024 · [Rejected](https://openreview.net/forum?id=1dY11GyZdp&noteId=p3VOjQ5Imm)

## Repeated values and repeated work are different measurements

[Equations 1–4](https://openreview.net/pdf?id=1dY11GyZdp#page=4) assign a shared sign to each region and learn a bitmap of zeros and ones. The whole layer uses three values but each region has two. [Appendix F](https://openreview.net/pdf?id=1dY11GyZdp#page=15) fixes region signs randomly before training. [Tables 2–5](https://openreview.net/pdf?id=1dY11GyZdp#page=5) favor balanced signs on CIFAR-10 and show a modest 88.4 to 88.7 change with the threshold-centered backward estimator. One specification needs repair. Page 4 requires region width at most C but also defines it with a maximum including C, incompatible with the C/2 ablation.

The strongest control is [§6.1](https://openreview.net/pdf?id=1dY11GyZdp#page=8). Running SumMerge with zero skipping disabled leaves signed and ordinary binary close on CPU. With it enabled, signed binary runs 1.26× faster than binary and 1.75× faster than ternary. [Appendix D](https://openreview.net/pdf?id=1dY11GyZdp#page=14) specifies floating-point arithmetic on Xeon Gold, best of 50 runs. The energy estimate comes from simulating 0% versus 65% sparsity on an accelerator. The [2.86× throughput](https://openreview.net/pdf?id=1dY11GyZdp#page=9) extrapolates from density. Neither figure is observed device battery life despite the [common response](https://openreview.net/forum?id=1dY11GyZdp&noteId=GcXI1wfvMa).

## The question that changed the comparison

- [pHUD](https://openreview.net/forum?id=1dY11GyZdp&noteId=kXLnb81W2u) asks who chooses each sign, which models enter each plot, why some baselines are absent and what remains when zero skipping is disabled. The [reply](https://openreview.net/forum?id=1dY11GyZdp&noteId=UnMIeBrrnK) explains fixed assignments, compares positive-only masks and identifies the underlying ResNets. [Clarification](https://openreview.net/forum?id=1dY11GyZdp&noteId=dWYEzGmOFj) and [Appendix E](https://openreview.net/pdf?id=1dY11GyZdp#page=15) matter for comparison. ImageNet baseline points come from the literature, whereas CIFAR comparisons use local runs.
- [ZM5v](https://openreview.net/forum?id=1dY11GyZdp&noteId=TzRiXAlbH1) challenges a universal tradeoff. An all-zero tensor maximizes both repetition and sparsity. [Authors](https://openreview.net/forum?id=1dY11GyZdp&noteId=7ZmAoMceVW) distinguish reuse of individual values from identical filters and [supply a more revealing comparison](https://openreview.net/forum?id=1dY11GyZdp&noteId=cHiC0GhA46). Signed versus positive-only gives 61.94 versus 55.23 ImageNet accuracy at 1.25× versus 1.29× speedup relative to binary. Changing one sign per filter seems cheap under this kernel. Counting possible patterns under uniformity cannot establish an inevitable relationship in trained weights. [Later clarification](https://openreview.net/forum?id=1dY11GyZdp&noteId=yIAT7uGvCq) limits the frontier to nonzero parameters and defers specialized architectures.
- [Ffqa](https://openreview.net/forum?id=1dY11GyZdp&noteId=mCx4CCdLyi) identifies overlap with region-wise PTQ and asks about linear layers. [Authors](https://openreview.net/forum?id=1dY11GyZdp&noteId=LY9wEqNngm) explain reuse of partial sums and distinguish zeros in the model from work the system actually skips. The [follow-up](https://openreview.net/forum?id=1dY11GyZdp&noteId=43dDF4zh4g) points to improved illustrations. Linear-layer extension remains a hypothesis, and the reported training starts from scratch.

The [chair](https://openreview.net/forum?id=1dY11GyZdp&noteId=MefX4ywAuT) acknowledges clarifications, retains novelty and description concerns and reports finding no evidence for a raised conflict of interest. For PTQ, permute sign assignments and zero patterns independently within a fixed byte budget. Measure reusable sums per tile, sign loads, activation traffic and latency distributions. [Appendix J](https://openreview.net/pdf?id=1dY11GyZdp#page=17) uses uniform tensors. Repeat with learned weights before assuming a larger alphabet destroys exploitable reuse.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Basis and limits |
| --- | --- | --- | --- |
| [pHUD](https://openreview.net/forum?id=1dY11GyZdp&noteId=kXLnb81W2u) | 60 | mixed | Asks about frozen versus learned signs and isolates the zero-skipping switch. Limited speedup is asserted without a target. |
| [ZM5v](https://openreview.net/forum?id=1dY11GyZdp&noteId=TzRiXAlbH1) | 70 | substantive | A counterexample tests whether the tradeoff is necessary and a sign-overhead question elicits a new control. Arithmetic reuse depends on the kernel. |
| [Ffqa](https://openreview.net/forum?id=1dY11GyZdp&noteId=mCx4CCdLyi) | 60 | substantive | Connects restricted local alphabets to prior regional quantization and proposes a linear-layer extension. The precedent is left broad. |

<!-- checked pages=1-17 reviews=all discussion=all -->
