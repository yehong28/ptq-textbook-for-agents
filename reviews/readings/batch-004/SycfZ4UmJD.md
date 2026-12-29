# BTT · Selecting the best transformation and deciding to use it

ICLR 2027 · [Submission](https://openreview.net/pdf?id=SycfZ4UmJD#page=1)

The idea is to mix simultaneously available token rows before activation quantization and unmix them after multiplying by the common weight matrix. A denoising step supplies those rows naturally. The algebra works anywhere the projection is shared, but the inference context determines whether mixing is meaningful.

## What cancels, and what remains coupled?

[Equation 3](https://openreview.net/pdf?id=SycfZ4UmJD#page=4) leaves the weight error unchanged. A channel rotation acts on the other axis and can stay frozen. The quantizer recomputes a range per transformed row. Its error, projected through the quantized weight and unmixed, can interact with the original weight error. [Page 5](https://openreview.net/pdf?id=SycfZ4UmJD#page=5) puts the bias after restoration, restores before nonlinear operations, and retains transformed padding through the multiply. Cropping just after the forward transform would lose signal even without quantization.

One consequence for transfer to autoregressive prefill deserves care. The exact arithmetic identity cancels future dependence. Rounding need not. Keep the prefix fixed, vary a later token in the same block and check the earlier output before relying on a causal attention mask.

[Equations 8–11](https://openreview.net/pdf?id=SycfZ4UmJD#page=6) compare 16 seeds and identity on a fixed stream collected with the new operation disabled. This is a clean local comparison. It does not test the stream encountered by a later module after every prior module has changed. The identity option guarantees no increase in that local **selection-set** loss. It says nothing about downstream quality.

[Tables 1–3](https://openreview.net/pdf?id=SycfZ4UmJD#page=8) make this distinction visible. FFN alone improves mean scores in all eight model, quantizer and precision groups. Adding attention reduces those gains in seven groups. On Dream W4A4 HumanEval with DuQuant, baseline 37.80 becomes 41.46 with FFN alone, 43.90 with attention alone and 32.93 with both. The interaction from the rounded means is −14.63 points. On MBPP the same calculation gives 47.80 − 49.40 − 44.20 + 43.80 = −2.00. The joint model still beats baseline on MBPP. Negative interaction and absolute deterioration are different claims.

[Table 4](https://openreview.net/pdf?id=SycfZ4UmJD#page=12) shows held-out reconstruction wins against the **mean candidate** in 73.7% and 73.0% of modules. Its module bootstrap is no interval for benchmark performance. Table 5's prose reverses the Dream comparison. K=64 beats K=32 on both displayed tasks, 41.46 versus 39.63 and 49.40 versus 48.00. K=128 is highest on all four columns. The [timing](https://openreview.net/pdf?id=SycfZ4UmJD#page=13) instead uses 64. [Pages 14–15](https://openreview.net/pdf?id=SycfZ4UmJD#page=14) supply examples with independent vertical scales. Only captions survive in the text extraction. They cannot establish population peak reductions.

## What happened when reviewers insisted on the same rule?

[6rwN](https://openreview.net/forum?id=SycfZ4UmJD&noteId=y6IjgbCavg) credited the algebra and reporting of regressions. The reviewer asked for fixed random seeds, forced activation, identity fallback, recollection with upstream changes, and matched costs. [The response](https://openreview.net/forum?id=SycfZ4UmJD&noteId=a18MiXnmf8) and [parallel answer to Kopb](https://openreview.net/forum?id=SycfZ4UmJD&noteId=SVDw7Ezf6d) reveal two different decisions.

| FFN output intervention | Enabled by fallback | HumanEval baseline → forced → fallback |
|---|---:|---:|
| DuQuant LLaDA | 32/32 | 34.15 → 39.02 → 39.02 |
| DuQuant Dream | 28/28 | 37.80 → 41.46 → 41.46 |
| QuaRot LLaDA | 0/32 | 32.93 → 39.02 → 32.93 |
| QuaRot Dream | 1/28 | 31.10 → 37.80 → 31.32 |

The original QuaRot fallback evaluation failed at its wrapper, so the paper used forced runs. On DuQuant the fallback could never be credited from these runs because no operator switched off. Random seeds already reached 38.73 ± 2.00 on LLaDA HumanEval. Selection adds .29 over the five-seed mean there and 3.08 on Dream MBPP. On QuaRot the same loss criterion rejects almost every intervention, including the collection that improved the forced-on point estimate. The authors now suggest optional fallback. Common calibration inputs across quantizers and random QuaRot controls remain absent.

6rwN's other concern survives. The authors confirm the joint configuration is the union of the standalone choices. They do not recompute ranks with upstream BTT enabled. The Dream joint HumanEval change has a paired 95% interval [−13.41, +3.66]. Even the FFN-only change of +3.66 spans [−4.27, +12.20], while MBPP's +5.60 spans [+1.20, +9.80]. Estimating uncertainty in the interaction requires all four prompt outcomes together. The authors also correct [page 7](https://openreview.net/pdf?id=SycfZ4UmJD#page=7). The launcher requested a prefix cache but logs show no caching for the Dream DuQuant baseline and FFN rows. Main Dream DuQuant selection uses 128 examples at four mask ratios. The 64/64 split is the separate validation experiment and the QuaRot protocol.

## A reviewer can be wrong on cost and right about the comparison

[Kopb](https://openreview.net/forum?id=SycfZ4UmJD&noteId=ytq2R7n6lY) appreciated the token-axis idea and asked what requires diffusion, how to compare specialist methods and how much search costs. The authors explain the simultaneous-token requirement and lack of matched specialist implementations. [The reviewer maintained weak rejection](https://openreview.net/forum?id=SycfZ4UmJD&noteId=rcXnLcjAFz) while treating 61 minutes 21 seconds and 58 minutes as deployment times and describing a single baseline. [The correction](https://openreview.net/forum?id=SycfZ4UmJD&noteId=W8ZpfMh7XD) matters. Those are **offline jobs over all projections** and several general baselines appear. The H800 fixed-work timings for FFN-only are 1.548 → 1.617 and .950 → 1.008 seconds per prompt, using INT8 GEMM on W4A4 codes. The backend is slower than the floating reference. The adaptive simulated Dream rerun in 6rwN's thread is another workload at 33.44 → 33.64 seconds. None measures native INT4 speed.

[The chair](https://openreview.net/forum?id=SycfZ4UmJD&noteId=tKLA2slyq3) relied on the unresolved specialist comparison. [Reject](https://openreview.net/forum?id=SycfZ4UmJD&noteId=4I5u6OyZ5N). Do not propagate the incorrect deployment time or discard the still-valid objection with it.

**Test to reuse.** Hold the set of eligible operations fixed and separately measure the value of candidate ranking, the decision to intervene, and simultaneous application. Recollect inputs after updating upstream choices. Compare each module's first choice, identity decision and regret under the new inputs before paying for another full-model search.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [Kopb](https://openreview.net/forum?id=SycfZ4UmJD&noteId=ytq2R7n6lY) | 70 | substantive | Questions whether simultaneous token processing is essential and brings the measured search time into the final recommendation. |
| [6rwN](https://openreview.net/forum?id=SycfZ4UmJD&noteId=y6IjgbCavg) | 70 | substantive | Proposes forced activation and recollection after earlier blocks change. These controls distinguish a harmless fallback from useful adaptation. |

<!-- checked pages=1-15 reviews=all discussion=all -->
