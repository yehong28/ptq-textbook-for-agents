# The Butterfly Effect in Large Language Model Quantization

Coverage | Paper: pp. 1–56 of 56 in the archived text extraction, including references and supplementary material. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 16 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=5oSJKHhm1N#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=5oSJKHhm1N) · [Chair](https://openreview.net/forum?id=5oSJKHhm1N&noteId=TS5it4qv7g) · [Reject](https://openreview.net/forum?id=5oSJKHhm1N&noteId=HqmKZjuzV9)

## Three meanings of reliability

A quantized model can change the wording, lose a correct answer or incur a large shift in next-token probabilities. Those are different events. Sections 2–3 (pp. 3–8) ask which local errors threaten a decision. Equation 1 propagates realized module errors through derivatives downstream. Theorem 2 says forward KL below a threshold determined by the two leading probabilities preserves the original winner. Above that threshold the direction of the change matters. The source-space decision radius applies to a linearized model. A nonlinear guarantee needs control of the omitted remainder.

The practical interventions use different information. Table 1 (p. 7) ranks layers using random-direction gain and local error. Restoring four layers in RTN-W3 recovers 83.1% of the p99 gap on Qwen2.5-3B, yet on Pythia random selection slightly leads. PAPA allocates bits using output KL from quantizing one module at a time on hard calibration inputs (Table 16, p. 48). BART trains a foldable correction. Table 11 (p. 36) shows GSM8K accuracy rising from 0.030 to 0.350 relative to GPTQ-W3, then only to 0.367 with extra tail weighting.

## What each reviewer made measurable

* [xNKm](https://openreview.net/forum?id=5oSJKHhm1N&noteId=4fw2UlUlTQ) saw that validating a Fisher approximation using measured output changes bypasses the very propagation one wants to predict. In the [direction test](https://openreview.net/forum?id=5oSJKHhm1N&noteId=uxsQ3mlJy6), holding norm and injection site fixed, randomization drops median within-module tail rank correlation from 0.976 to 0.536. For the complete model, summed linear predictions have tail correlation 0.537 and a relative RMS remainder of 0.873. The [same-word risk test](https://openreview.net/forum?id=5oSJKHhm1N&noteId=crev1YLDby) and [paired repairs](https://openreview.net/forum?id=5oSJKHhm1N&noteId=njjZsYAruo) separate prediction from intervention. Scaling predicted KL by the decision threshold gives 0.916 AUROC for losing a correct word. Yet on those W4 items all three repairs lower mean KL while the number harmed moves from 52 to 48, 51 or 53. [Matching stabilization and supervision](https://openreview.net/forum?id=5oSJKHhm1N&noteId=MKDitVyvyE) also matters. Output KL reduces harmful words against hidden-state matching by 23.75 points without auxiliary token loss and 4.20 with it.
* [vCFf](https://openreview.net/forum?id=5oSJKHhm1N&noteId=zHivd1xitF) asked what hard-input selection adds to existing KL allocation and how BART compares to LR-QAT. The authors [corrected the selection rule](https://openreview.net/forum?id=5oSJKHhm1N&noteId=yCHk72oa9I) from the manuscript's top tenth to eight of 48 in the test. Across seven rotated-GPTQ models [worst-1% token KL falls 4.69%](https://openreview.net/forum?id=5oSJKHhm1N&noteId=a4x4CptVYF) versus all-input forward KL. The worst-5% interval includes zero. LR-QAT with the transferred objective beats BART in the short comparison. The [explicit tail penalty](https://openreview.net/forum?id=5oSJKHhm1N&noteId=mBrIzJ2FhK) has uncertain additional benefit. [Timing and sampling](https://openreview.net/forum?id=5oSJKHhm1N&noteId=CsCtIBmVDt) put PAPA scoring at 3.8 times Hessian collection time. On [IFEval](https://openreview.net/forum?id=5oSJKHhm1N&noteId=bLLQNlz0Yt), 97.04% of responses differ lexically but 11.83% of all items lose a success. The reviewer [initially held](https://openreview.net/forum?id=5oSJKHhm1N&noteId=7Hw5uUUYi2), then [raised the score](https://openreview.net/forum?id=5oSJKHhm1N&noteId=BjOhJkzTRw) after [clarification](https://openreview.net/forum?id=5oSJKHhm1N&noteId=hwg8JvsJN9).
* [hsPw](https://openreview.net/forum?id=5oSJKHhm1N&noteId=gSH4C7nnYN) asked about guarantees, prior art, newer quantizers, Gaussian noise, cost and readability. [Measured KL certifies](https://openreview.net/forum?id=5oSJKHhm1N&noteId=d1h5Z98H3X) 52.7% of 512 labeled W4 prefixes. Separate trajectory coverage reaches zero at 16 tokens. The [source bound certifies none](https://openreview.net/forum?id=5oSJKHhm1N&noteId=1lw7dIdckm) in the reported full runs, and the authors acknowledge prior work on the output threshold. [Modern quantizers](https://openreview.net/forum?id=5oSJKHhm1N&noteId=NKiSNFcDSS) still show heavy concentration. [Norm-matched Gaussian noise](https://openreview.net/forum?id=5oSJKHhm1N&noteId=Rr78V40Hv3) yields much smaller p99 KL. [One HQQ promotion](https://openreview.net/forum?id=5oSJKHhm1N&noteId=7IcXZxbJxp) already recovers [70.6% versus 75.3% with four](https://openreview.net/forum?id=5oSJKHhm1N&noteId=Mqo2nFR1OP). The reviewer [maintained concern over clarity](https://openreview.net/forum?id=5oSJKHhm1N&noteId=HLHUoyJRio), followed by a [revision explanation](https://openreview.net/forum?id=5oSJKHhm1N&noteId=gv2PdO5ksn).

## What to retain after rejection

The [chair](https://openreview.net/forum?id=5oSJKHhm1N&noteId=TS5it4qv7g) credited the added controls but questioned novelty, generality and readability. Keep the strongest predictive result separate from the competing repair rules. Report rescued and newly harmed cases on fixed labeled examples alongside KL. A successful prediction of vulnerability need not identify the best intervention.

## What the supplement changes

Three details materially narrow the argument. The layer probe injects before the block while the measured error arises after it (§H.4, pp. 42–43). It includes a Jacobian the equation for that error excludes. The mixed-precision ranking uses a shared RTN proxy even for deployments with GPTQ (§J.1, p. 47). At 7B the ranking beats Hessian selection on KL over previously difficult sequences, 0.506 versus 0.529, yet trails it on p99, 0.610 versus 0.596 (Table 18, p. 50). Protecting the old tail can leave a new tail elsewhere.

The strongest illustration of why to count both directions appears in Table 14 (p. 46). Qwen2.5-32B-Instruct’s HumanEval pass rate is 87.8% at both precisions. A full 12.2% of items switch outcome, half in each direction. Even at full precision, altering batch size changes 53% of 48-token WikiText trajectories in the two-model control (Table 6, p. 21). A study of lost capabilities should compare outcome regressions under these numerical controls too.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [xNKm](https://openreview.net/forum?id=5oSJKHhm1N&noteId=4fw2UlUlTQ) | 70 | substantive | Identifies a circular check that uses measured output changes to validate prediction of those same changes. |
| [hsPw](https://openreview.net/forum?id=5oSJKHhm1N&noteId=gSH4C7nnYN) | 50 | mixed | Relevant questions about noise and cost are mixed with broad requests. The acknowledgment offers little process evidence. |
| [vCFf](https://openreview.net/forum?id=5oSJKHhm1N&noteId=zHivd1xitF) | 70 | substantive | Presses on input selection beyond KL allocation and updates conditionally on a clearer limitations discussion. |

<!-- checked pages=1-56 reviews=all discussion=all -->
