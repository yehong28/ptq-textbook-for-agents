# Precision Engineering an Activation Function

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 6 author replies and 2 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=W1nwTn1Nsu#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=W1nwTn1Nsu) · [Chair](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=NB9j6Q9UER) · [Reject](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=iE9DBXi9Se)

## Can the winning model perform the task?

ReLog takes the exponent and fractional mantissa of positive inputs shifted by one, adds them after subtracting the exponent bias and returns zero on the negative side. This uses Mitchell’s piecewise-linear approximation to a logarithm (pp. 3–4, 18). The engineering goal is to compress large activations with inexpensive operations while retaining a linear region near zero. Three different questions follow. Does compression help? Is there anything special about this approximation? Does its implementation buy useful speed?

The recurrent experiment in Table 1 (p. 6) finds zero divergences in 240 ReLog runs against 107 with ReLU. Proposition 1 bounds forward states in an idealized recurrence. Its proof needs two repairs. For negative inputs the absolute-value step requires an inequality. Zero is always a fixed point of the comparison map, with a second, positive root when the matrix infinity norm exceeds ln 2. Taking the largest fixed point preserves the bound. Bounded states alone cannot guarantee trainability. At learning rate 0.1 all three reported gates fail on C-MAPSS (p. 6).

## A request for a metric overturns a claim

[BRim](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=WaJ6Q5F1k0) questions generation quality, extrapolation from one custom CNN, edge efficiency and the run totals. The [reply](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=5aCQM7QVIu) supplies a missing factor of three learning rates and retains the single CNN. The [general correction](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=65pkiulFYF) reidentifies Table 4’s training loss (p. 8) as best-epoch validation MSE. All nine comparisons still favor ReLog after correction. Yet every activation produces noise, with FID around 445.

Each 16×16 RGB patch contains 768 values. The 384-wide input projection discards at least half the directions of independent Gaussian noise, placing a floor of 0.50 on expected per-coordinate prediction MSE. The headline FP32 result of 0.5060 sits just above it. Changing both resolution and patch size produces structured images. Across three seeds ReLog scores 145.3 FID against GELU’s 133.5, with no statistically resolved differences. This small test cannot establish equivalence. The authors retract superiority, and [BRim](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=tUbqfHmNt6) is satisfied.

[mfSb](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=GEz2TuECil) asks for a shape control and equal time. [Exact log](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=PDyauMkjMx) beats ReLog on Weierstrass regression and is statistically unresolved on the second regression. Alternative knot placements remain open. [Matched epochs](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=NV5BlQp6cw) took about 8,800 versus 7,000 seconds.

[JegK](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=qJBMITehPi) asks for actual device performance, training code provenance and other stabilizers. The [new timings](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=m6Fl12ld2i) favor ReLog over GELU and SiLU in scalar microcontroller inference but place it 8.9 times behind ReLU. Eager lower-precision training paths are expensive. The [implementation reply](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=Npk2x6woP9) restores WikiText-2 with no significant gains, confirms Appendix A’s kernel fixes were never merged, including the nonfinite guard, and leaves tanh and normalization untested. [JegK](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=770ykCR3JJ) and the [chair](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=NB9j6Q9UER) find little evidence for a system benefit.

## What to keep

A failed task can yield precise rankings. Before multiplying seeds, inspect outputs from each baseline and derive how much target information the input can carry. Compare the best achievable loss with a trivial predictor. Only after this check can a smaller residual be interpreted as useful progress.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [mfSb](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=GEz2TuECil) | 60 | substantive | Requests an exact shape comparison at equal time. The held-out comparisons discriminate functional form from approximation. |
| [BRim](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=WaJ6Q5F1k0) | 70 | substantive | Questions both generated output quality and the run count. The new metric reveals failure despite precise rankings. |
| [JegK](https://openreview.net/forum?id=W1nwTn1Nsu&noteId=qJBMITehPi) | 70 | substantive | Follows device timing through to a qualified objection about overall efficiency. The measured kernel supports only a narrower claim. |

<!-- checked pages=1-19 reviews=all discussion=all -->
