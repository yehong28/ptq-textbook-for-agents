# Which quantization ideas lost to a simpler control?

ICLR 2027  /  26 December 2026

A method can beat a published baseline while its distinguishing idea adds little or even makes the result worse. The revealing comparison keeps the rest of the recipe fixed and replaces just that idea.

Open the reading guide (workspace file `ptq/research_notes/review_synthesis/negative_directions.html`) · [Check the H-Scale identity](check_scale_weighting.py) · [Review archive and coverage](README.md)

[Compare 15 textbook cases by benchmark, model and result](../../../output/negative-results.html#iclr)

Each quotation links to the original reviewer note. Bold emphasis is added. Questions sometimes prompted new experiments, whose results appear separately. Review excerpts are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

## Reading order

- **FR-PTQ** — Fisher weighting wins on the metric the paper questioned
- **QUASAR** — Clipping search explains about 97% of the INT2 loss reduction
- **H-Scale** — One math benchmark accounts for the average gain
- **KLIQ** — The attention curvature term hurts perplexity in two of three models
- **SignRoundV2** — Moving the gradient matters more consistently than preventing cancellation
- **QuMix** — Dropping query weighting from the basis improves the result
- **TempoQuant** — Rotation alone beats the full calibration algorithm
- **RoleQ** — Distillation nearly erases the scale placement advantage at 8B
- **OScaR** — Token scaling adds 0.12 points after rotation
- **ResCom** — Changing the repair input matters more than changing the solver
- **Low-bit recurrent states** — A residual buffer helps most on the model where simple accumulation fails
- **COMPACT** — A missing uniform control changes the NormalFloat conclusion
- **SODSS** — The authors replaced their original headline after larger tests

I screened the local ICLR 2027 catalog by formal decision, reviewed the existing paper assessments and searched the archived discussions for controls and changes of claim. The 345 rejected submissions have 1,079 official reviews and 2,705 discussion notes. I selected 13 cases for closer examination. This is a curated list, not an estimate of prevalence. Two adjacent examples cover split learning and pruning. The linked notes identify the source of each result. Revised tables can differ from the original submissions. A rejection can have several causes. The public record does not establish private intent or AI use.

“Claim changed” marks a documented shift in emphasis or a withdrawn claim. “Claim narrowed” marks an explicit limit on a mechanism. “Controlled comparison” is my reading of a measured contrast. “Missing control” leaves the mechanism unresolved. Lower perplexity (PPL) and KL divergence are better. Higher task scores are better. Small numerical differences alone do not establish statistical significance.

## FR-PTQ — Fisher weighting wins on the metric the paper questioned

Weights · Claim changed

**Hypothesis**

The paper argues that matching layer outputs can preserve perplexity while losing task accuracy. A Fisher penalty should protect the channels that matter for downstream tasks.

> “damping alone already outperforms FR-PTQ on accuracy and the **Fisher weighting improves only perplexity**, which the paper itself argues is the wrong target.”
>
> [Reviewer 4aTP · Follow-up](https://openreview.net/forum?id=FZvhlChEep&noteId=WZYAoRxE3g) · On accuracy versus perplexity

**What happened**

Corrected Llama-3-8B GPTQ, five seeds, three choices of regularization strength per method, matched total diagonal. At INT3, six-task multiple-choice accuracy was 43.36% for GPTQ, 46.49% with generic Fisher and 47.07% with uniform damping. At INT4 it was 61.71%, 61.83% and 61.97%. At INT3, Fisher did win on mean WikiText-2 and PTB perplexity, 27.72 vs 36.85 for damping and 40.43 for shuffled Fisher.

**What survived**

The reviewer flags the change of metric. The authors acknowledge overstated GPTQ gains after fixing a one-sequence calibration bug and emphasize other solvers, stability and complementarity. Combined Fisher and damping reached 47.25% and 22.39 PPL with nine parameter pairs. That is three times the search budget. There is a signal in where the penalty goes, but the corrected GPTQ test gives no clear task advantage over equal damping.

**What I would test**

Mix a unit-mean Fisher diagonal with a uniform diagonal while keeping the total fixed. Give each rule the same three strengths. Choose on validation data, then measure held-out accuracy and PPL separately. Include shuffled Fisher. A result on PPL alone cannot settle the accuracy claim.

[Paper](https://openreview.net/pdf?id=FZvhlChEep) · [Corrected protocol](https://openreview.net/forum?id=FZvhlChEep&noteId=xQtlREPrjV) · [Tables R3–R4](https://openreview.net/forum?id=FZvhlChEep&noteId=eqyQAADWYK) · [Reviewer](https://openreview.net/forum?id=FZvhlChEep&noteId=WZYAoRxE3g) · [Reply](https://openreview.net/forum?id=FZvhlChEep&noteId=1OTENnz2Rf) · [Chair](https://openreview.net/forum?id=FZvhlChEep&noteId=ZL8KR43mNZ) · [Decision](https://openreview.net/forum?id=FZvhlChEep&noteId=qxnh7p2loF)

## QUASAR — Clipping search explains about 97% of the INT2 loss reduction

Training · Controlled comparison

**Hypothesis**

Use Adam’s second moment as a cheap approximation to curvature when fitting quantization scales. The experiment changes how the quantizer weights reconstruction errors. The optimizer itself is not replaced.

> “The ablation study in Table 8 indicates that **most improvements originate from clipping-range search**.”
>
> [Reviewer x6Zb · Official review](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=wzh9R5h7Kz) · On Table 8

**What happened**

Original Table 8, Qwen3-4B-Thinking-2507, INT2 distillation. Held-out KL fell from 0.175 to 0.164 with weighting alone, to 0.114 with uniform search every step and to 0.112 with both. Search at initialization alone scored 0.172. The share from uniform search is (0.175 − 0.114) / (0.175 − 0.112) ≈ 97% using rounded values.

**What survived**

The paper itself credits search. In a separate rebuttal run at INT2, weighting added 1.0 point to the five-task mean and 6.0 on RULER. Because RULER is in the mean, the other four tasks averaged about −0.25 points of change. This does not imply four individual losses. At INT4 the KL reductions were 8.1% for search, 11.3% for weighting and 13.8% together. A broad dismissal of curvature would miss this reversal.

**What I would test**

Hold clipping candidates and update frequency fixed. Compare uniform, Adam and within-group shuffled Adam weights at INT2 and INT4. Measure retrieval and the other four tasks separately. If shuffling preserves the result, the channel identities are doing little work.

[Paper](https://openreview.net/pdf?id=Dhg6TEC1WG) · [Review](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=wzh9R5h7Kz) · [New runs](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=mTJUennwwf) · [Chair](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=usXdUJ6OI8) · [Decision](https://openreview.net/forum?id=Dhg6TEC1WG&noteId=bDWlnxSEYH)

## H-Scale — One math benchmark accounts for the average gain

Weights · Controlled comparison

**Hypothesis**

Search nearby NVFP4 scales with a diagonal Hessian estimate so that a bad fit on an important weight costs more. Uniform search over the same scale candidates is the key control.

> “The new downstream ablation shows a 0.44-point average gain over uniform search, **concentrated mainly in AIME25**, rather than a consistent improvement across tasks.”
>
> [Reviewer XbHx · Follow-up](https://openreview.net/forum?id=ypARYhkNKF&noteId=DbA1iZaKTM) · On the added task breakdown

**What happened**

In the Qwen3.8-27B rebuttal experiment, round-to-nearest scored 59.57, uniform scale search 60.57 and H-Scale 61.01. H-Scale minus uniform gave GPQA −0.22, AIME24 −0.21, AIME25-15 +2.50, LCB-v5 −0.28 and IFBench +0.41. The four scores excluding AIME25-15 averaged a change of −0.075 points.

**What survived**

The authors emphasize layer reconstruction and stronger results on other backbones in Table 5. The reviewer asks for a matched activation-weighted search. The main-setting description also changed between the manuscript and discussion. Concentration in one benchmark weakens a general claim, although it may be a real gain on that task.

**What I checked**

Equation 4 uses diag(XᵀX), exactly the channelwise mean squared activation times the sample count. With identical inputs, residuals and tie handling, this positive factor cannot change the winner. Our synthetic check found zero differences over 4,096 groups of 16 residual candidates, and 383 changes versus uniform weights. This verifies the identity in float64. Other activation statistics or compensation rules can differ.

[Paper](https://openreview.net/pdf?id=ypARYhkNKF) · [Appendix K results](https://openreview.net/forum?id=ypARYhkNKF&noteId=UHXr7Vvxuf) · [Reviewer](https://openreview.net/forum?id=ypARYhkNKF&noteId=DbA1iZaKTM) · [Chair](https://openreview.net/forum?id=ypARYhkNKF&noteId=fYUauza9bH) · [Decision](https://openreview.net/forum?id=ypARYhkNKF&noteId=zXA7HvTzlB)

## KLIQ — The attention curvature term hurts perplexity in two of three models

Weights · Missing control

**Hypothesis**

Replace a standard weight reconstruction metric with curvature that tracks attention probabilities. Also choose quantization parameters in stages and compensate for upstream error.

> “**does not isolate** the effect of using the KL-derived curvature factors versus the KL search objective”
>
> [Reviewer kdek · Official review](https://openreview.net/forum?id=3zKL0tfzM3&noteId=a7v6FIOz9H) · On the original comparison

**What happened**

In the W2 QuaRot ablation with matched activation order, Llama-3-8B C4 perplexity went from 25.10 for TurboBoA to 26.18 with the new curvature, 25.36 after staged search and 24.97 after compensation. Zero-shot averages went 51.78 → 51.97 → 52.67 → 53.00%. Curvature alone also hurt 3B PPL (30.12 → 30.87) but helped 1B (56.97 → 56.41).

**What survived**

The full method recovers the loss. This cumulative ablation cannot tell us whether search and compensation need the new curvature. Original Table 4 gives a second warning. Relative to no parameter search, staged search improved 8 of 10 PPL comparisons but lowered five-shot MMLU on all five models. That is a different comparison from staged versus independent calibration.

**What I would test**

Keep search, compensation, rotation, candidate grids and ordering identical. Replace only the discrete rounding metric with the standard one. Check that the compensation implementation really stays unchanged. If the cheaper version ties, use it as the baseline for a new rounding rule.

[Paper](https://openreview.net/pdf?id=3zKL0tfzM3) · [Reviewer](https://openreview.net/forum?id=3zKL0tfzM3&noteId=a7v6FIOz9H) · [Component table](https://openreview.net/forum?id=3zKL0tfzM3&noteId=yfW35Wwerw) · [Chair](https://openreview.net/forum?id=3zKL0tfzM3&noteId=tyFUx2Tl39) · [Decision](https://openreview.net/forum?id=3zKL0tfzM3&noteId=UhN3VGmz6J)

## SignRoundV2 — Moving the gradient matters more consistently than preventing cancellation

Weights · Claim narrowed

**Hypothesis**

Score each layer by summing absolute gradient–error products. If signed contributions cancel, taking absolute values before summing should reveal fragile layers that an absolute dot product misses.

> “The sign-cancellation argument motivating the L1 form is **not supported in these results**.”
>
> [Reviewer XfZ4 · Follow-up](https://openreview.net/forum?id=wHrRhsSB8Q&noteId=aGX6aV6vux) · On the proposed explanation

**What happened**

A reviewer reports revised Table 7 on Qwen3-14B GSM8K. DeltaLoss scored 1.74%, the absolute dot product 54.81%, LLM-MQ 49.43% and BF16 88.19%. This is an allocation ablation. The authors report that the same collapse did not occur when paired with full SignRoundV2 or AWQ. They could not isolate its cause.

**What survived**

The authors emphasize evaluating gradients at quantized weights and explicitly downplay the L1 reduction. The chair credits the change in evaluation point. Absolute dot product did better on INT, whereas L1 retained some benefit on MXFP. The size of the GSM8K gap calls for a reproduction before attributing it to cancellation.

**What I would test**

Cache one gradient and error tensor per layer. Compare both reductions on exactly those tensors, then rank equal-byte upgrades against actual held-out loss reductions. Check masks, stop tokens and output parsing before interpreting a generation collapse.

[Paper](https://openreview.net/pdf?id=wHrRhsSB8Q) · [Revised Table 7 review](https://openreview.net/forum?id=wHrRhsSB8Q&noteId=aGX6aV6vux) · [Authors](https://openreview.net/forum?id=wHrRhsSB8Q&noteId=K3DlNOlN9U) · [Unresolved cause](https://openreview.net/forum?id=wHrRhsSB8Q&noteId=OdmA1B8RGN) · [Chair](https://openreview.net/forum?id=wHrRhsSB8Q&noteId=3tIW5MycDZ) · [Decision](https://openreview.net/forum?id=wHrRhsSB8Q&noteId=RX6Ie6i6Ew)

## QuMix — Dropping query weighting from the basis improves the result

Cache · Claim changed

**Hypothesis**

Query statistics should identify important directions in cached keys. Use them both to construct the basis and to decide how many bits each direction gets.

> “Could the authors provide a more detailed ablation comparison on **query-weighted basis and query-aware bit allocation separately**?”
>
> [Reviewer U8G6 · Official review](https://openreview.net/forum?id=lNkc5LGSt4&noteId=OUFU7EVN2P) · Question before the added comparison

**What happened**

The authors separated these steps on SDAR-8B. At 1.55 bits, query-guided allocation added 2.4 points at a fixed basis. Keeping the allocation rule and replacing the query-weighted basis with ordinary key PCA raised ten-task LongBench performance from 39.1 to 43.0. The variants were within about one point on Nemotron.

**What survived**

The authors explicitly moved the central claim to allocation. The result suggests trying a simpler algorithm. The evidence does not establish why the two uses of query information interact. In particular, it does not establish that all basis learning is harmful.

**What I would test**

Start with key PCA plus query-aware allocation. Fit bases with increasing amounts of query information on one draw and allocate on another. Compare both fixed and query-aware allocation at equal actual bytes. Check code tasks separately, since the original difference was concentrated there.

[Paper](https://openreview.net/pdf?id=lNkc5LGSt4) · [Reviewer](https://openreview.net/forum?id=lNkc5LGSt4&noteId=OUFU7EVN2P) · [Authors’ separation](https://openreview.net/forum?id=lNkc5LGSt4&noteId=TYf3oHyr92) · [Revision](https://openreview.net/forum?id=lNkc5LGSt4&noteId=YSpc2nAHnp) · [Chair](https://openreview.net/forum?id=lNkc5LGSt4&noteId=tvhV5bIVg7) · [Decision](https://openreview.net/forum?id=lNkc5LGSt4&noteId=rr7gKtkUyH)

## TempoQuant — Rotation alone beats the full calibration algorithm

Weights · Controlled comparison

**Hypothesis**

Masked diffusion models visit different masking states as they generate. Measuring where quantization hurts most should make state-aware calibration better than a fixed rotation.

> “In particular, the additional ablation results show that **Rotation-only (52.06%) outperforms the full TempoQuant framework (50.88%)**, while removing CVaR further improves accuracy to 51.15%.”
>
> [Reviewer ore8 · Follow-up](https://openreview.net/forum?id=RlWsMbYAy8&noteId=FEuybgRAp0) · On the added baseline

**What happened**

Table 2 reports 50.88% vs DLLMQuant++ at 45.13% on seven LLaDA-8B-Instruct W4A4 tasks. The seed-42 ablation gives 52.06% for the rotation backbone alone, 50.88% for the full method, 51.15% without the tail-risk term and 36.52% without rotation. Rotation alone wins by 1.18 points.

**What survived**

The reply highlights a better predictor of distortion and two small gains inside the full method. Guided clipping adds 0.32 points and guided weighting adds 0.39 over matched uniform weighting. Both can be true while the whole addition loses. These comparisons concern conditional scoring on the stated model and seed.

**What I would test**

Add only state-guided clipping to rotation, then only uniform clipping with the same candidates. Run three paired calibration draws with fixed masks. Require a gain over both rotation and uniform clipping before restoring any other training term.

[Paper](https://openreview.net/pdf?id=RlWsMbYAy8) · [Ablation](https://openreview.net/forum?id=RlWsMbYAy8&noteId=j6cuMoxDzc) · [Reviewer](https://openreview.net/forum?id=RlWsMbYAy8&noteId=FEuybgRAp0) · [Cost](https://openreview.net/forum?id=RlWsMbYAy8&noteId=7axFb0qg9s) · [Chair](https://openreview.net/forum?id=RlWsMbYAy8&noteId=qeYE22N9I0) · [Decision](https://openreview.net/forum?id=RlWsMbYAy8&noteId=fzUVDcLgxK)

## RoleQ — Distillation nearly erases the scale placement advantage at 8B

Weights · Claim narrowed

**Hypothesis**

Choose the axis that shares a scale according to each matrix’s role in the network. The useful control swaps just that axis while retaining rotation, codes of the same precision and the same training budget.

> “Under the full pipeline at 8B, **RoleQ and per-OC tie after SD** (per-OC is even ahead on MMLU)”
>
> [Reviewer B8BY · Follow-up](https://openreview.net/forum?id=QsD8PLNCMA&noteId=W8gfRzEdLM) · On the comparison after distillation

**What happened**

Qwen3-8B-Base, one ternary plane, about 1.59 bits per weight. The distilled method beats matched-rate distilled Qronos on MMLU, 47.59% vs 33.16%. Inside RoleQ, ordinary per-output-channel scales scored 48.91%. Before distillation, role-based placement improved WikiText-2 PPL from 28.53 to 22.42. After distillation the gap shrank to 11.48 vs 11.33.

**What survived**

The authors report that the post-distillation differences fall within two-seed variation and emphasize the pre-distillation and 14B results. The 8B evidence supports an advantage for the starting point. It gives little support for a large final accuracy effect at this training budget.

**What I would test**

Save checkpoints at 0, 25, 100 and 400 distillation steps for both placements. Compare time to a fixed held-out score and final quality separately. If the curves converge, the practical question is whether the initial advantage saves meaningful training time.

[Paper](https://openreview.net/pdf?id=QsD8PLNCMA) · [Authors’ matched controls](https://openreview.net/forum?id=QsD8PLNCMA&noteId=rRZfWKdecV) · [Reviewer](https://openreview.net/forum?id=QsD8PLNCMA&noteId=W8gfRzEdLM) · [Chair](https://openreview.net/forum?id=QsD8PLNCMA&noteId=ldrd9o76zl) · [Decision](https://openreview.net/forum?id=QsD8PLNCMA&noteId=9Qgaey0WWA)

## OScaR — Token scaling adds 0.12 points after rotation

Cache · Claim narrowed

**Hypothesis**

Tokens with very different norms share a range in a quantized key cache. Balancing their norms should protect small tokens even after channel rotation.

> “**The gains in the main experiments are small**, and performance on some tasks is below that of existing methods.”
>
> [Reviewer oJor · Official review](https://openreview.net/forum?id=UkH0vfqnDF&noteId=EqthCFONc5) · Related concern about overall gains

**What happened**

Qwen3-8B, two-bit keys and values, LongBench-E eight-task mean. With value processing fixed, plain scored 47.66, scaling alone 47.84, rotation alone 48.33 and both 48.45. The chair reports 2–6% overhead against the same INT2 backend.

**What survived**

The authors agree to soften the primary-bottleneck claim. They provide evidence that imbalance increases local key error. The small incremental mean gives much less evidence that correcting it is important for average task performance. The chair separates the speed of the underlying kernel from the additional transformation.

**What I would test**

On one fixed cache trace use the ratio of token norms to flag groups before quantization. Apply scaling only to those groups. Compare output error and latency with rotation alone and random selection of the same number of groups.

[Paper](https://openreview.net/pdf?id=UkH0vfqnDF) · [Four-way control](https://openreview.net/forum?id=UkH0vfqnDF&noteId=hi33Jin7zy) · [Chair](https://openreview.net/forum?id=UkH0vfqnDF&noteId=eDOwEmYl4l) · [Decision](https://openreview.net/forum?id=UkH0vfqnDF&noteId=0gCkwVqlPe)

## ResCom — Changing the repair input matters more than changing the solver

Weights · Claim changed

**Hypothesis**

A small low-rank branch can repair an existing quantized model. The fitting procedure and the branch input are separate sources of improvement.

> “The evidence therefore supports **the usefulness of residual information** more strongly than the additional value of the particular low-rank construction”
>
> [Reviewer wXch · Official review](https://openreview.net/forum?id=KzeQR3Rqgi&noteId=AZypvE58sO) · On what the repair branch learns

**What happened**

On a frozen Llama-3-8B W4A4 model, WikiText-2 PPL was 7.7077. Rank-32 repair using rounded activations worsened it to 8.327. Unrounded activations gave 7.242 and rounding residuals 7.147. With identical moments and storage, four fitting rules fell within 0.007 PPL of each other. A separate 105.25 MiB comparison gave 7.1366 for channel restoration vs 7.1465 for dense repair, statistically unresolved.

**What survived**

The authors explicitly withdraw solver novelty. Their case for adding a repair branch to an already calibrated model is stronger. Access to information lost in rounding appears more consequential in this test than the detailed regression rule.

**What I would test**

Hold rank, sites and fitting fixed. Compare cheap approximations to the rounding residual with unrounded activations and the exact residual, including activation traffic. Stop if the cheap inputs lose the advantage over ordinary channel restoration at matched bytes.

[Paper](https://openreview.net/pdf?id=KzeQR3Rqgi) · [Factor separation](https://openreview.net/forum?id=KzeQR3Rqgi&noteId=0vOFRsFNWw) · [Claim withdrawn](https://openreview.net/forum?id=KzeQR3Rqgi&noteId=x4Qr3QHBf8) · [Matched bytes](https://openreview.net/forum?id=KzeQR3Rqgi&noteId=4LeE7cxbKi) · [Chair](https://openreview.net/forum?id=KzeQR3Rqgi&noteId=qrje07EMFr) · [Decision](https://openreview.net/forum?id=KzeQR3Rqgi&noteId=C7ECeorfon)

## Low-bit recurrent states — A residual buffer helps most on the model where simple accumulation fails

Cache · Controlled comparison

**Hypothesis**

Repeated low-bit rounding erases small recurrent updates. Accumulate several updates before rounding and then retain a low-rank residual across merges. The question is what the second step buys.

> “for GDN, GLA, and Mamba2, **most of the improvement comes from periodic merging** rather than retaining low-rank residuals across merges.”
>
> [Reviewer RwJP · Follow-up](https://openreview.net/forum?id=ZnHqRTCr2K&noteId=Bw1uyBFsBH) · On the three named architectures

**What happened**

At 8K on WikiText-103 with the merge interval fixed, GDN perplexity went from 79.76 with per-step INT4 to 27.59 with periodic rounding alone and 26.85 with retention. The corresponding GLA numbers were 66.55 → 26.00 → 24.86 and Mamba2 37.43 → 29.54 → 28.78. RetNet went 1193 → 80.77 → 28.80.

**What survived**

The authors identify periodic rounding as part of their algorithm. The chair questions the general contribution of retention. RetNet is a strong counterexample to abandoning the idea. On that model, the authors measured 73% of updates still being lost at a merge.

**What I would test**

Allocate the extra residual storage only where a calibration trace shows persistent update loss after merging. Compare with longer merge intervals and uniform retention at equal live bytes on fresh sequences. Measure at 1K and 8K before attempting longer contexts.

[Paper](https://openreview.net/pdf?id=ZnHqRTCr2K) · [Matched merge intervals](https://openreview.net/forum?id=ZnHqRTCr2K&noteId=NZr9OFISTa) · [Follow-up](https://openreview.net/forum?id=ZnHqRTCr2K&noteId=yVhcHNbQwp) · [Chair](https://openreview.net/forum?id=ZnHqRTCr2K&noteId=NlgEMgNz88) · [Decision](https://openreview.net/forum?id=ZnHqRTCr2K&noteId=rLYpl2byMC)

## COMPACT — A missing uniform control changes the NormalFloat conclusion

Adjacent · Claim changed

**Hypothesis**

The abstract identifies blockwise NormalFloat as the most consistent compressor of activations for split vision-language training. This comparison needs to hold the block size fixed.

> “What happens if the NormalFloat levels in Ql are **replaced by a uniform codebook** while retaining the same 64-element blocks”
>
> [Reviewer cvWs · Official review](https://openreview.net/forum?id=7nJpaxcCEv&noteId=gxSfnk3KId) · Question before the added control

**What happened**

In the added four-bit comparison over four medical VQA tasks, PaliGemma scored 20.80% with per-tensor uniform quantization, 36.43% with block-64 uniform and 35.99% with block-64 NormalFloat. Qwen scored 44.70% vs 44.66% for the two block-64 options and InternVL scored 43.90% vs 44.03%. One epoch, seed 42.

**What survived**

The chair specifically records a change in emphasis to the split-learning framework. The framework already appeared in the submission. The new result weakens the codebook recommendation. A per-tensor Lloyd–Max result of 35.96% on PaliGemma also cautions against treating small blocks as universally necessary.

**What I would test**

Before designing a new codebook, cross codebook choice with group size and hold metadata cost fixed. Report task performance as well as reconstruction error. This is adjacent evidence from activation compression, outside weight-only PTQ.

[Paper](https://openreview.net/pdf?id=7nJpaxcCEv) · [Factorial comparison](https://openreview.net/forum?id=7nJpaxcCEv&noteId=tV1sYFsfFu) · [Framework argument](https://openreview.net/forum?id=7nJpaxcCEv&noteId=3WTDEIbHPF) · [Chair](https://openreview.net/forum?id=7nJpaxcCEv&noteId=qEzgFP0O2C) · [Decision](https://openreview.net/forum?id=7nJpaxcCEv&noteId=78PJy4L7RZ)

## SODSS — The authors replaced their original headline after larger tests

Adjacent · Claim changed

**Hypothesis**

The submitted abstract proposes detecting changes in training dynamics from checkpoints and weighting the training path by regime to estimate parameter importance. The original already warns that the per-parameter Hessian diagonal cannot be recovered this way.

> “**the revision substantially diverges from the original submission** with new claims, new experiments, different results and a major re-write of the paper.”
>
> [Reviewer P3kD · Follow-up](https://openreview.net/forum?id=tHh8TREObl&noteId=g2snoCk8Pu) · On the changed manuscript

**What happened**

The general response explicitly reports that larger tests undermined the original headline. The authors removed regime weighting, lost to magnitude pruning on ResNets and found per-weight second differences dominated by noise. The revision instead combines stored optimizer history. On Pythia-410M at 50% sparsity the revised path score gave 45.8 PPL against 50.3 at the endpoint.

**What survived**

The title and method changed. The chair called for a fresh submission. This is the clearest documented rewrite here, and the authors openly explain the negative findings. The replacement evidence concerns pruning, so it is a methodological analogy for quantization.

**What I would test**

If training snapshots already exist, compare a plain path sum, a final-state score and a regime-weighted path at equal sparsity. Separate global from per-layer thresholds. Do not launch new pretraining to recover this signal.

[Paper](https://openreview.net/pdf?id=tHh8TREObl) · [General response](https://openreview.net/forum?id=tHh8TREObl&noteId=4FjxoLjLpw) · [Direct comparison](https://openreview.net/forum?id=tHh8TREObl&noteId=pDznTDVoUG) · [Reviewer](https://openreview.net/forum?id=tHh8TREObl&noteId=g2snoCk8Pu) · [Chair](https://openreview.net/forum?id=tHh8TREObl&noteId=Sdq0KaSJjq) · [Decision](https://openreview.net/forum?id=tHh8TREObl&noteId=XZmDLpvK5h)

## Three experiments I would fund first

These are my suggested experiments. Costs cover quantization or calibration only, before evaluation, engineering, loading, queueing and replications. They use the authors’ hardware as a reference. Intel runtimes remain unmeasured. The odds are subjective estimates that the specific change misses the stated gain if the baseline reproduces. Use paired prompts and calibration draws. If the interval spans the target, call it unresolved.

### FR-PTQ — First choice for a new weight quantizer

Use Qwen3-8B INT3 and four fixed rules for diagonal loading. Compare uniform, normalized Fisher, shuffled Fisher and a 50/50 blend of uniform and Fisher. Give each rule the same three strengths. Reuse one Fisher pass. Select each strength on held-out validation text as in the paper. Reserve a separate test set and verify how many calibration examples the solver actually sees.

My estimate is a 70–85% chance the blend misses a 0.5-point improvement over the better of uniform and Fisher on the six-task mean. The reported Llama gain over damping was only 0.18 with more tuning. If the blend wins, the next test is an adaptive blend selected by agreement of two calibration splits.

13 computations per draw. Table 7 gives 321.2 s for Fisher and 376.7 s for one Qwen3-8B GPTQ build at INT4. That is about 81 minutes on one H100 for 12 builds and one Fisher pass at the reported rates. This is an INT4 reference for an INT3 proposal.

[Paper](https://openreview.net/pdf?id=FZvhlChEep) · [Corrected protocol](https://openreview.net/forum?id=FZvhlChEep&noteId=xQtlREPrjV) · [Tables R3–R4](https://openreview.net/forum?id=FZvhlChEep&noteId=eqyQAADWYK) · [Reviewer](https://openreview.net/forum?id=FZvhlChEep&noteId=WZYAoRxE3g) · [Reply](https://openreview.net/forum?id=FZvhlChEep&noteId=1OTENnz2Rf) · [Chair](https://openreview.net/forum?id=FZvhlChEep&noteId=ZL8KR43mNZ) · [Decision](https://openreview.net/forum?id=FZvhlChEep&noteId=qxnh7p2loF)

### KLIQ — Most informative missing comparison

Use Llama-3.2-3B W2. Cross ordinary versus attention-aware rounding curvature with the original versus staged search and compensation package. Four arms are enough to see whether the curvature gain changes sign once the rest of the method is in place. Keep the clipping grid, order and calibration samples fixed.

My estimate is a 60–75% chance the attention-aware metric misses a 0.5-point zero-shot improvement over ordinary curvature in the enhanced package. The isolated gain was 0.51 at 3B but only 0.19 at 8B. If a benefit emerges only with compensation, test that interaction independently.

Table 8 gives 28.35 and 37.24 minutes for the two endpoints on an 80 GB A100. Four builds would take about 113–149 minutes if intermediate variants run in that range.

[Paper](https://openreview.net/pdf?id=3zKL0tfzM3) · [Reviewer](https://openreview.net/forum?id=3zKL0tfzM3&noteId=a7v6FIOz9H) · [Component table](https://openreview.net/forum?id=3zKL0tfzM3&noteId=yfW35Wwerw) · [Chair](https://openreview.net/forum?id=3zKL0tfzM3&noteId=tyFUx2Tl39) · [Decision](https://openreview.net/forum?id=3zKL0tfzM3&noteId=UhN3VGmz6J)

### TempoQuant — Fastest way to drop an unnecessary component

Run rotation alone, rotation with uniform clipping and rotation with state-guided clipping on LLaDA-8B W4A4. Use the same candidate list and masking draws. Leave the tail-risk penalty off. Start with the reported seed and verify the original rotation-only result before replicating.

My estimate is a 75–90% chance guided clipping misses a 0.5-point seven-task advantage over both controls. Its reported gain inside the full method was 0.32 points, and the full method trailed rotation alone.

Three arms × three draws. The authors report 14.1 minutes and 38.3 GB peak for a full calibration. Nine full calibrations would be about 127 minutes. The simpler arms may be substantially faster.

[Paper](https://openreview.net/pdf?id=RlWsMbYAy8) · [Ablation](https://openreview.net/forum?id=RlWsMbYAy8&noteId=j6cuMoxDzc) · [Reviewer](https://openreview.net/forum?id=RlWsMbYAy8&noteId=FEuybgRAp0) · [Cost](https://openreview.net/forum?id=RlWsMbYAy8&noteId=7axFb0qg9s) · [Chair](https://openreview.net/forum?id=RlWsMbYAy8&noteId=qeYE22N9I0) · [Decision](https://openreview.net/forum?id=RlWsMbYAy8&noteId=fzUVDcLgxK)
