# Quantizing reasoning models

A model solves an equation, pauses to check a sign and changes its answer. Should the quantizer preserve that pause? It depends on whether the check rescues a mistake or starts another page of redundant work. A short calibration paragraph gives little evidence about either outcome.

## Core

### A uniform baseline with two ways to run it

First change only the weights. For each eligible linear projection, partition each output row into groups of 128 consecutive inputs. Let $s$ be the group’s largest absolute weight divided by seven. For nonzero groups form

$$c=\mathrm{clip}(\mathrm{round}(w/s),-7,7),\qquad u=sc.$$

Use nearest rounding with ties to even. Encode an all-zero group as zeros with unit scale. Store the scales in FP16 and verify the packed result against a reconstruction using the stored scales. Keep activations, the attention cache, embeddings, normalization and vocabulary head in their original precision. This W4A16 baseline isolates errors introduced by rounding the projection weights.

Choose prompts outside the test set. Record the template, reasoning mode, tokenizer, decoding policy, length cap and answer parser. Run two experiments.

**Replay.** On the same recorded token IDs, compare the original and compressed next-token distributions at each position. Both networks build their own hidden states and caches. The text history is held fixed.

**Generation.** Allow each model to choose its own continuation. Save token IDs, stop reason, any final-answer boundary and the task score. A single early change may send the models to different valid proofs. The first unequal token locates a fork. Whether that fork matters requires an outcome.

### Which histories receive weight?

Let $p$ be the original conditional distribution and $q$ the compressed one for a fixed prompt. Cap responses at $T$ tokens and pad completed responses with an absorbing symbol assigned probability one by both models. Let $h_t$ denote the history before token $t$.

The probability of a response is the product of its conditional probabilities. Take the logarithm of the ratio of the two products and average over responses drawn from $p$. The result is the chain rule for relative entropy.

$$D_{\mathrm{KL}}(p\|q)=\sum_{t=1}^T\mathbb{E}_{h_t\sim p}D_{\mathrm{KL}}(p_t\|q_t).$$

Here $p_t$ and $q_t$ condition on the **same** history. The sum includes the decision to stop. Replay can estimate this quantity if its histories follow the reference sampling policy. A collection of polished human solutions, or only the teacher’s successful responses, weights histories differently. Top-k filtering can even give $q$ zero probability on a token allowed by $p$.

Consider a first token selecting the short or long proof with probabilities $(0.9,0.1)$ under $p$ and $(0.6,0.4)$ under $q$. Suppose each proof proceeds identically in both models after this choice. Every later replay divergence is zero. The first contributes

$$0.9\log(0.9/0.6)+0.1\log(0.1/0.4)\approx0.2263$$

nats. A per-token average over long traces can hide this one consequential decision. Inspect the sequence sum and the positions of its largest terms.

### From a fork to a token bill

Suppose both proofs are correct and take 100 and 1,000 tokens in total. The reference spends 190 tokens per problem on average. The compressed model spends 460. At twice the token rate the compressed model still takes about 21% longer on average for decoding. The entire difference comes from one transition probability.

For a general stopping time $L$, let $S_t$ be the probability that token $t$ is required. The number of tokens produced up to a cap $T$ is the sum of indicators that each position is reached. Taking expectations gives

$$\mathbb{E}[\min(L,T)]=\sum_{t=1}^T S_t.$$

Let $r_t$ be the probability of stopping at token $t$ conditional on reaching it. Then $S_{t+1}=S_t(1-r_t)$. Even a modest change early can affect every subsequent term.

With a cap of 500, assume the long proof fails without a final answer. The reference now uses $0.9\times100+0.1\times500=140$ tokens per attempt with 90% success. Its pooled cost is about 156 tokens per success. The compressed model uses 260 per attempt with 60% success, or about 433 per success.

Report the whole survival curve around the cap. If later tokens are slower because attention reads a growing cache, replace each term by $S_t$ times the mean cost conditional on reaching that position. Include failed runs and prefill when evaluating an actual service.

## Methods

### ScaleQ and self-generated calibration

Suppose a search for low-bit parameters sees questions followed immediately by answers. Its reconstruction loss never measures the model in the middle of checking a derivation. ScaleQ-1.58 changes which histories supply the loss.

Its underlying CAT-Q encoder gradually sharpens a differentiable weight mapping toward three values, reconstructing outputs across sliding windows of layers. A group of 128 weights is exported as $U=sC$ with entries of $C$ in $\{-1,0,1\}$. The nominal 1.58 is $\log_2 3$. A straightforward two-bit packing with a 16-bit scale costs 2.125 bits per weight.

AYOT samples domain problems and runs the original target model to obtain intermediate text and answers. The default setup pads or truncates 2,048 examples to 2,048 tokens each. Fit the encoder to these sequences. Compare against supplied answers and another teacher’s traces. Match token count, optimizer steps and context-length policy.

[ScaleQ, p. 8, Table 4](https://arxiv.org/pdf/2608.01078v1#page=8) reports the following Qwen3-4B ternary results in percent.

| Calibration | MATH-500 | HumanEval+ |
| --- | ---: | ---: |
| Domain examples | 24.20 | 17.88 |
| Stronger teacher | 31.80 | 16.46 |
| Target model itself | 58.40 | 53.98 |

A stronger teacher can supply better answers in a style the target rarely visits. To separate these explanations, measure correctness and prefix coverage independently. See [the encoder, pp. 4–5, Section 2](https://arxiv.org/pdf/2608.01078v1#page=4) and [the group and calibration settings, p. 16, Appendix C](https://arxiv.org/pdf/2608.01078v1#page=16).

### FisherQuant and competing solutions

A calibration trajectory can also supply a measure of **which weight errors matter**. For each prompt $i$, sample $M$ responses from the original model. Holding sampled token IDs fixed, differentiate the sum of their conditional log probabilities.

$$g_{ij}=\nabla_\theta\log p_\theta(y_{ij}\mid x_i).$$

Center the response gradients within each prompt to form rows $a_{ij}=g_{ij}-\bar g_i$. With $N$ responses in total, stack the rows in $A$. For a small parameter change $d$, the variance of the first-order log probability shifts, averaged across prompts, is

$$d^\top Fd=\|Ad\|_2^2/N,\qquad F=A^\top A/N.$$

With one response per prompt every row vanishes. With two shifts of 1 and 3 the centered score is 1. With shifts of 2 and 2 it is zero.

[FisherQuant, Sections 2–3, Eqs. 1–7](https://arxiv.org/html/2612.33476#S2) approximates the diagonal by summing $\mu_k u_{k,r}^2$ over leading eigenpairs of $F$ for parameter $r$. Use these importances plus damping to weight squared errors when choosing among legal group scales. On small models compute eigenvectors from the response-space Gram matrix $AA^\top/N$ and map back with $A^\top$, normalizing each nonzero direction.

The diagonal approximation loses interactions. If a centered gradient is $(1,1)$, errors $(1,-1)$ and $(1,1)$ tie under diagonal scoring. Their exact squared projections are 0 and 4. Test the selected grid on complete responses.

### Which projections need a precise path?

When activations are rounded too, a weight-only score can miss the dominant error. [FisherQuant, Section 3.2, Eqs. 8–9](https://arxiv.org/html/2612.33476#S3.SS2) evaluates whole projections. For a fixed response, form the local change in output using the intended weight and activation quantizers.

$$\Delta Y=Q_W(W)Q_X(X)-WX.$$

Contract it with the gradient of the response log probability at the original output. This yields one scalar per response and projection.

$$z_{ij}=\langle\nabla_Y\log p_\theta(y_{ij}\mid x_i),\Delta Y_{ij}\rangle_F.$$

Rank protection candidates by within-prompt variance of these shifts, averaged over prompts. A large perturbation shared by every solution can score below a smaller one that reverses their relative preference. For a byte budget, charge the incremental cost of restoring a projection, then verify the selected set together.

There is a useful warning in [Appendix C.2](https://arxiv.org/html/2612.33476#A3.SS2). On Qwen3-8B at 3.59 bits per weight with AIME calibration, replacing GPTQ’s range choice with a Fisher-guided variant reduced the reported prefix KL from 0.0398 to 0.0338. AIME pass@1 fell from 69.17% to 63.33% and truncation rose from 6.3% to 16.9%.

That comparison concerns a particular range-search variant. It demonstrates why an improved replay score cannot certify an end-to-end gain. Keep the original low-bit build as a control and report the calibration domain explicitly.

### RECAP and the history inside attention

Long responses are expensive calibration examples. Cutting them into independent windows removes the history later queries read. [RECAP, Section 3.2, Eqs. 5–7](https://arxiv.org/html/2610.15259#S3.SS2) reconstructs one active block while preserving its prefix.

Cache full-precision inputs and reference outputs for a layer. For an active block beginning at position $P$, rebuild keys and values for earlier positions from the saved inputs using the current quantization parameters and original positions. Compute queries, attention outputs and feed-forward outputs only for the active block. Let gradients pass through historical keys and values. Refresh that prefix at every update.

At fixed parameters, averaging losses over equal blocks recovers the full-sequence mean if positions, causal support and quantization statistics match. With unequal blocks weight by token count. A range fit over an entire sequence can change when evaluated on a shorter block. A detached cache can preserve the forward loss and still give the wrong gradient.

[Section 3.3, Eqs. 8–10](https://arxiv.org/html/2610.15259#S3.SS3) adds a penalty for errors in heavily read history. With query $q$, attention probability $a_t$, output $y$ and head width $d$, perturbing just key $k_t$ gives the first-order change

$$\delta y=\frac{a_t}{\sqrt{d}}(v_t-y)q^\top\delta k_t.$$

The same key error can be harmless when $v_t$ is near the current output. A value error contributes $a_t\delta v_t$. RECAP pools key-direction statistics by position bucket and cache head to limit the cost of modeling these effects.

### ConciseQuant and unnecessary reflection

A model may repeat a verification step long after it has the answer. [ConciseQuant, Section 4, Eqs. 1–6](https://arxiv.org/html/2612.24291#S4) estimates a direction $v$ in the residual stream. Label paragraph boundaries by whether the following text checks work, changes approach or continues execution. Subtract the mean execution state from the pooled mean of the first two classes and normalize.

At each matched boundary compare the compressed and original states in the same basis. During rotation learning, supplement language-model training with the mean of

$$[\max(0,v^\top(h_q-h_{\mathrm{fp}}))]^2.$$

This penalizes excess movement along $v$. A negative shift receives no penalty, even if the model skips a useful check.

After rounding, repeat the measurement. Let $b$ contain the positive parts of the remaining shifts, $u$ the unit direction in the deployed basis and $X$ the input columns of the preceding down projection. With damped general-data second moment $G$, solve

$$\min_t\|X^\top t-b\|_2^2+\rho t^\top Gt.$$

Replace the floating target by $W-ut^\top$ and rerun GPTQ on this projection. Before rounding, the change along $u$ on input $x$ is exactly $-t^\top x$. No extra adapter is needed.

[Section 4.3 and Table 1](https://arxiv.org/html/2612.24291#S4.SS3) report Qwen3.5-9B W4A4 under a 10,000-token limit. Against SpinQuant, strict MATH-500 accuracy rose from 48.2% to 56.4%. Permissive accuracy rose from 64.8% to 69.6%. The smaller second gain makes the extraction rule part of the result.

### Recovery at the first wrong step

When calibration fails to recover a skill, identify what broke before changing the training budget. A missing answer delimiter, a wrong inequality and a correct derivation that runs past its cap call for different interventions.

[Quantization Meets Reasoning, Section 3.2](https://arxiv.org/html/2505.11574v4#S3.SS2) identifies problems the original model solves and its quantized counterpart misses. The authors locate the first erroneous step and ask stronger models to complete a corrected solution from the preceding work. They pair corrected and erroneous responses for direct preference optimization.

This spends additional training compute. Track which parameters remain trainable, how the optimizer sees the quantizer and whether the final update requires another export. Re-evaluate that packed model.

For Llama-3.2-3B-Instruct with GPTQ W4A16, [Table 2, p. 9](https://arxiv.org/pdf/2505.11574v4#page=9) reports MATH-500 accuracy of 15.0% for unaligned recovery on the error set and 33.0% with step alignment. MMLU moved from 59.94% to 59.90%. The [local reading notes](../../research_notes/fast_calibration/Quantization-meets-reasoning.md) record the size-matched random control.

When reproducing the comparison, separate the benefit of choosing hard problems from the benefit of where supervision begins. Match training tokens as well as example counts. Audit ambiguous first-error labels by hand. If a response fails on line two, the experiment may never reveal whether the model could handle line ten. A later category can appear rare simply because an earlier failure dominates.

## Future work

### Can calibration cover a wrong turn?

Teacher-generated traces cover histories the original model visits. A compressed model can take a different branch, then spend thousands of tokens on histories absent from those traces. Would it help to calibrate on the student’s own mistakes, or would this waste capacity on branches the next quantizer would avoid?

Start with the self-generated calibration design in [ScaleQ](https://arxiv.org/pdf/2608.01078v1#page=5). Build one initial low-bit model. Generate paired runs from both models on disjoint development prompts. Create three banks of equal size. Use teacher histories, student histories and a mixture enriched for histories shortly after divergence. Replay each bank through the teacher to obtain targets on the **actual** prefix. Keep the candidate format, supervised token count and optimization steps fixed.

One explanation predicts that the mixed bank improves recovery conditional on a wrong turn. Another predicts that merely seeing more long prefixes supplies the gain. Add teacher histories matched by domain and distance from the prompt. For stochastic decoding, include independent teacher-versus-teacher runs to estimate how much divergence occurs without quantization.

On fresh problems, force both candidates onto the same previously recorded branches for a fixed number of tokens, then release them. Also run ordinary generation from the start. Improved recovery under forced prefixes with no free-generation gain would suggest those branches are too rare or no longer visited. Measure the new branch frequencies before collecting another round of student data.

### When does checking the answer pay?

The one-sided penalty in [ConciseQuant](https://arxiv.org/html/2612.24291#S4.SS2) raises a specific question. Can an offline quantizer reduce repetitive checking without also making the model less willing to repair a genuine mistake?

Use problems with independently verifiable intermediate states. Arithmetic transformations and programs with executable tests are practical starting points. Construct paired prefixes that differ in one step. In one version the current result is correct. In the other a plausible sign or boundary error makes further work necessary. Match length, style and position. Include naturally occurring mistakes to test whether synthetic edits are too conspicuous.

Compare a common low-bit baseline, a one-sided direction penalty and a version gated during calibration by the verifier’s judgment of the current state. In the gated version penalize excess reflection only on verified-correct prefixes. Give each method the same rotation budget and compare before and after any rank-one correction. The verifier supplies training labels only.

Inspect the probability of reaching a correct answer after a wrong prefix, the probability of spoiling a correct result and the additional tokens spent in each condition. Repeat on held-out problem families with no supplied prefix. If a direction mainly tracks paragraph style, paraphrasing verification phrases should disrupt the result. If the gated objective saves tokens on correct states but still harms repair on wrong ones, test whether both behaviors share the same sensitive weight groups. A useful saving must survive that repair test.
