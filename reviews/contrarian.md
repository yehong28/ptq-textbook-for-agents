# 6 · Which assumptions about quantization are worth challenging?

**I would start with the belief that bigger models are easier to quantize.** A reviewer used it to decide which experiment an author could safely skip. In another thread, switching one operation changed the apparent relationship between model size and quantization damage. Together those reviews suggest an experiment that would change how people extrapolate from small models.

The most useful disagreement has three parts. Someone acts as if a rule is reliable. Someone else has a good reason for seeing the opposite. There is a way to tell which situation a new model is in *before* quantizing the whole thing.

The six sections below distinguish a reviewer’s premise from an observation, a question or a counterargument. The stronger claims under test are my formulations. Results linked to author replies are author reports. The proposed experiments and rankings are judgments. The acceptance labels refer to the linked submissions in the [archive](forums.tsv).

## 1. Does size protect a model, or does the quantizer unlock that protection?

> For W2, in the past research, it has been proven that larger LLMs are less sensitive to quantization.

[Reviewer a5T8, Evaluating the Generalization Ability of Quantized LLMs](https://openreview.net/forum?id=ClkfwM3STw&noteId=Wfp8Cr2Lb3) · ICLR 2025, rejected · [Human-led estimate 60% · mixed](readings/b/ClkfwM3STw.md#reviewer-evidence)

> Larger models are impacted less by quantization compared to smaller models, why?

[Reviewer tcZR, SpinQuant](https://openreview.net/forum?id=ogO6DGE6FZ&noteId=wCAzUpsBu9) · ICLR 2025, accepted · [Human-led estimate 60% · substantive](readings/d/ogO6DGE6FZ.md#reviewer-evidence)

W2 in the first quote means the reviewer's second weakness. The reviewer explicitly excused the authors from testing a series of sizes and asked for the largest model. The [authors deferred the 70B run](https://openreview.net/forum?id=ClkfwM3STw&noteId=ZOdCKlVf0x). The second reviewer asked for an explanation of a trend. The [SpinQuant authors invoked redundancy](https://openreview.net/forum?id=ogO6DGE6FZ&noteId=9IwErjTTz9) and acknowledged a competing effect from outliers.

**Why both effects could be real.** Extra channels can offer many ways to represent the same feature. But one extreme value sets the spacing for every coordinate that shares its quantization scale. More channels can worsen that exposure when the group grows with the layer. Equal bit width need not give equal numerical damage.

The [SpinQuant rebuttal, answer 7](https://openreview.net/forum?id=ogO6DGE6FZ&noteId=njm1VnkhVQ) and [final Table 16](readings/d/ogO6DGE6FZ.md) allow a within-recipe comparison across sizes. All three Llama 2 sizes use four-bit weights and activations with a 16-bit cache. RTN rounds to the nearest code. Read each row across sizes. The final solver can affect which rotations get learned, so comparing the last two rows vertically need not hold the fitted matrices fixed.

| WikiText perplexity, lower is better | 7B | 13B | 70B |
|---|---:|---:|---:|
| [Floating point, Table 1](https://openreview.net/pdf?id=ogO6DGE6FZ#page=7) | 5.5 | 5.0 | 3.3 |
| RTN | 2,000 | 7,000 | 200,000 |
| SpinQuant with Hadamard and RTN | 6.1 | 5.4 | 3.9 |
| SpinQuant with Hadamard and GPTQ | 5.9 | 5.2 | 3.8 |

Even the successful rows complicate the story. For rotated RTN, the absolute excess perplexities are 0.6, 0.4 and 0.6. The corresponding excess log losses, calculated as log of the perplexity ratio to floating point, are about **0.104, 0.077 and 0.167 nats per token**. The 70B model is the best compressed predictor here and suffers the largest excess log loss. Rounding in the published table limits precision. The catastrophic RTN row shows a failed recipe and says little about sensitivity near a usable operating point.

**What would settle it.** Cross three sizes within a family with an equivalent rotation on or off and fixed group width versus one scale per whole row. Keep the activation format, token prefixes, calibration budget and evaluation split fixed. Measure two curves separately.

1. How much relative output error does a fixed quantizer induce at each size?
2. How much excess log loss results from the same injected relative error? Replay actual error directions rescaled to common magnitudes at corresponding depths. Include matched random directions to test whether orientation matters.

If larger models tolerate the same perturbation better but generate larger perturbations, scaling helps robustness and hurts the quantizer. If the size advantage survives both controls across families and objectives, I would keep size as a planning rule. If the sign changes with group width, the more useful predictor is how many coordinates share an extreme. See [activation quantization](../core/activations.md).

**Does this belief travel from inference to training?**

> This phenomenon is also observed in low-bit post-training quantization, where larger models are less affected by quantization.

[Reviewer mgM3, To FP8 and Back Again](https://openreview.net/forum?id=pNgyXuGcx4&noteId=MxJIpQcqb1) · [Rejected](https://openreview.net/forum?id=pNgyXuGcx4&noteId=42HVqLEFRm) · [Human-led estimate 70% · substantive](readings/d/pNgyXuGcx4.md#reviewer-evidence)

The [reviewer followed up](https://openreview.net/forum?id=pNgyXuGcx4&noteId=HOL7cTIePy) after the authors pointed to failures on a larger model. Showing that some failures persist at 7B leaves the slope unresolved. The [final reply](https://openreview.net/forum?id=pNgyXuGcx4&noteId=kxySkuRqRw) explains an additional complication. The large-model evidence came from masking mantissa bits. The actual FP8 package was tested at small scale. The two experiments differ in scaling, exponent range and which operations change. Even 5,000 steps of the masking experiment expose the larger Llama to twice as many token positions. [What the paper and correspondence establish](readings/d/pNgyXuGcx4.md)

A trained model can absorb a perturbation in its final weights yet be difficult to train through repeated perturbations. Take a common checkpoint at each size. Measure the immediate evaluation loss after rounding, restore it, then branch into full- and reduced-precision training on the same token stream. Evaluate both branches in high precision at common token counts. This separates an inference penalty from a changed training trajectory. Compare *gaps* across sizes and report both at a common token budget and at comparable stages of training. A team extrapolating from short runs needs to know how often a promising branch fails later.

**When the same belief raises the bar for evidence**

> if quantization robustness naturally improves with scale, it remains unclear whether MoTE itself contributes meaningfully to the observed gains

[Reviewer WdCd, MoTE](https://openreview.net/forum?id=lnF1grFlBK&noteId=KPf5tq3biS) · ICLR 2026, rejected · [Human-led estimate 60% · substantive](readings/d/lnF1grFlBK.md#reviewer-evidence)

The first reviewer above used the size premise to excuse a missing experiment. Here the same premise supplies a competing explanation and calls for an extra control. The authors defend a useful system-level comparison under an expert memory cap. Rebuilding the 3B means from the five tasks shared by [Tables 2 and 3](readings/d/lnF1grFlBK.md) shows how little that comparison alone says about mechanism. Of the 4.32-point advantage after compression, 0.62 was already present and 3.70 comes from different losses under **different** compression recipes. One recipe quantizes every expert after training. The other already trained ternary routed experts and now quantizes only the shared one. To learn whether size changes the value of the proposed training recipe, compare its advantage over the same within-architecture alternative at each size. To choose a device configuration, compare complete systems at the same device budget.

## 2. What decision is justified by calling four bits nearly lossless?

> Meanwhile, standard INT4 methods (GPTQ, AWQ) and MXFP4 are well-established as near-lossless versus FP16 on these same benchmarks.

[Reviewer 5DEc, RampQ](https://openreview.net/forum?id=IQIVM8DEHx&noteId=mlslQlXBB8) · ICLR 2027, rejected · [Human-led estimate 70% · substantive](readings/b/IQIVM8DEHx.md#reviewer-evidence)

> Given that 4-bit quantization is acknowledged as nearly lossless with tolerable latency,

[Reviewer d4yW, AnyBCQ](https://openreview.net/forum?id=XPIEkFdEDi&noteId=FbWl7lPH0G) · ICLR 2026, accepted · [Human-led estimate 60% · substantive](readings/c/XPIEkFdEDi.md#reviewer-evidence)

Both reviewers used the premise to question the value of going lower. The first meant MMLU and GSM8K. The second asked for a use case for very lossy two-bit decoding. The objection is reasonable when four bits already fits the intended workload. In the [AnyBCQ extension](https://openreview.net/forum?id=XPIEkFdEDi&noteId=V9JeeiOWiY), Qwen3-32B scored 81.85 on MMLU at FP16, 80.70 at four bits and 70.70 at two.

**First test the claim on the reviewer's own benchmarks.** In the [RampQ follow-up](https://openreview.net/forum?id=IQIVM8DEHx&noteId=X07LqOVb9f), Llama 3.2 3B scores 26.00 on GSM8K in FP16. The four-bit results are 20.62 with GPTQ, 20.24 with AWQ, 18.57 with MXFP4 and 21.91 with RampQ. Even the strongest reported four-bit mean loses 4.09 points. Small variation across the three RampQ quantization seeds cannot explain that gap. This is a smaller model than the one in the original comparison. [The 13B results](readings/b/IQIVM8DEHx.md) are closer and point in different directions on the two tasks.

**Two further ways the inference can fail.**

- **The average is the wrong promise.** On Qwen2.5-3B-Instruct, [the GPTQ W4 reply](https://openreview.net/forum?id=5oSJKHhm1N&noteId=bLLQNlz0Yt) gives enough information to recover [paired counts](demand.md). On IFEval the net loss was 5 of 541 prompts. Among the 319 that full precision passed, 64 failed after quantization. That is a **20.1% regression rate conditional on prior success**, alongside 59 newly passed examples. These observations concern a different model and task from the reviewer's benchmarks. Their relevance depends on whether existing successes have special value.
- **The model fits but the request does not.** [RampQ's authors](https://openreview.net/forum?id=IQIVM8DEHx&noteId=qOuCQetGzB) estimated that under a 24 GiB cap, Qwen3-32B with a 28,672-token FP16 cache would leave 1.34 GiB for other allocations at 3.5 bits and exceed the cap by 0.31 GiB at 4 bits. They extrapolated the RampQ weights from another model. A successful launch at 3.5 bits remained unverified. A four-bit model with a smaller cache format is an obvious competitor.

**Contrarian experiment.** Compare four-bit weights with compressed cache, sub-four-bit weights with a full cache, and a smaller model at higher precision. Allocate identical total device memory and a fixed service deadline. Give every arm the same requests, including the long tail. Record the fraction completed correctly, counting failures to fit. Plot it against context length alongside a separate regression rate on previously successful requests. Choose the tolerable loss on each metric before viewing the results.

I would abandon a sub-four-bit method if an equally tuned four-bit model with cheaper cache meets both limits across the requested lengths. If the winner changes exactly when memory fills, the finding concerns **which tensor deserves the next byte**. That remains useful when the weight quantizer changes.

## 3. Must calibration data look like future traffic?

> The PCA basis and bit allocation depend on a representative calibration dataset.

[Reviewer B6EH, KV Cache Transform Coding](https://openreview.net/forum?id=aNVKROYpLB&noteId=j2gKWLupAX) · ICLR 2026, accepted · [Human-led estimate 60% · substantive](readings/c/aNVKROYpLB.md#reviewer-evidence)

> Why does synthetic calibration match or beat real-data calibration in several settings?

[Reviewer VpHg, PromptQ](https://openreview.net/forum?id=28zRRzqKQA&noteId=DQlSVcQaXL) · ICLR 2027, rejected · [Human-led estimate 70% · substantive](readings/a/28zRRzqKQA.md#reviewer-evidence)

The second reviewer raised alternative explanations including a weak real-image baseline, little room for improvement and variance. That is a challenge to the comparison. It leaves open what a representative sample actually needs to represent.

**The strongest case for matching.** A calibration sample estimates which directions future inputs will excite. A rare direction entirely absent from the sample can be rounded away. A larger sample from the wrong domain can estimate the wrong covariance very precisely.

**The opening.** For fixed candidate weight errors E₁ and E₂ and input second moment H, the gap in squared output loss is

    gap(H) = tr[(E₁ᵀE₁ − E₂ᵀE₂) H].

Only the sign is needed to choose between these candidates. A huge domain shift in a direction where both candidates make identical errors is irrelevant to that choice. A tiny shift along a direction that separates two nearly tied candidates can flip the choice. A flip on a near tie can also be cheap. This calculation holds for a shared input and fixed candidates. Fitting new scales on the sample changes the candidates themselves.

Two replies show why those qualifications matter.

- [KVTC, Mistral NeMo 12B](https://openreview.net/forum?id=aNVKROYpLB&noteId=696w4U1iPK). At nominal 32× compression, switching from web plus math calibration to assembly code moved GSM8K from 63.1 to 55.2, MMLU from 64.4 to 64.2, and Lost in the Middle retrieval from 98.1 to 99.6. Both report a 31–43× range. The experiments also differ in document lengths. Task dependence is visible even though topic alone has yet to be isolated.
- [PPCC, rejected at ICLR 2027](https://openreview.net/forum?id=dbB7Ni8kVL&noteId=BpqbVNSjCP). On Llama-3.1-8B Base at 3.25 bits the selected sample beat random calibration by 1.41 points with PricePTQ and 0.40 with AMQ, then lost 7.73 with HIGGS allocation. All three perplexities improved. The sample drove both configuration selection and final GPTQ fitting, so these numbers alone cannot assign blame.

**What would settle it.** Construct two equal-token samples on purpose. One matches the deployment topics and the other matches the projected loss gaps for a small set of candidate pairs. Estimate those target gaps from a pilot split, charge that data to both arms, and reserve unseen pairs and prompts. First freeze all candidates and measure how much loss the chosen candidate leaves on the table. Then freeze the chosen configuration and vary only the data used for fitting. Finally repeat with another allocator.

If matching the gaps transfers only to familiar candidates, it is a specialized selection procedure. If the same small sample works on unseen operators and a different task mix, it suggests a reusable calibration set organized around **the choices a compressor must make**. See [calibration](../core/calibration.md).

## 4. When should a smaller reconstruction error make us more suspicious?

> WUSH-KV substantially reduces reconstruction error, and these gains translate into strong 2-bit perplexity and downstream accuracy across multiple model sizes and tasks.

[Reviewer D9xd, WUSH-KV](https://openreview.net/forum?id=BQw5Oc71cg&noteId=WD0nkalmJT) · ICLR 2027, rejected · [Human-led estimate 60% · mixed](readings/a/BQw5Oc71cg.md#reviewer-evidence)

> Despite lower block reconstruction MSE, MXFP4 and NVFP4 sometimes show worse perplexity or downstream accuracy.

[Reviewer PYqh, TReQ](https://openreview.net/forum?id=m6tf9gModK&noteId=NcHm6tGza4) · ICLR 2027, rejected · [Human-led estimate 70% · substantive](readings/d/m6tf9gModK.md#reviewer-evidence)

> This reveals that lower reconstruction error does not necessarily lead to lower training loss.

[Reviewer 9ybh, TWIST](https://openreview.net/forum?id=B89z3BkMJN&noteId=gl72j6esnu) · ICLR 2027, accepted · [Human-led estimate 70% · substantive](readings/a/B89z3BkMJN.md#reviewer-evidence)

All three report observations. The interesting question is narrower than whether mean squared error ever fails. **Can we predict when to refuse a local improvement even after it generalizes to fresh data?**

For a fixed downstream mapping with Lipschitz constant L, shrinking a perturbation tightens the worst-case output bound L times its norm. That is a good reason to minimize error if little else is known. It says nothing about where a particular perturbation points. A toy readout that uses only the first coordinate is unaffected by error (0, 2) and harmed by (1, 0), even as squared error falls by 75%.

The [TReQ authors' frozen FlatQuant test](https://openreview.net/forum?id=m6tf9gModK&noteId=kmCpcxvuzT) reduced held-out layer MSE by 7.28% with no statistically detected KL or MMLU improvement. In the same reply, output refitting on a fixed Ministral INT4 WUSH checkpoint reduced held-out KL from 0.41369 to 0.37289 and raised MMLU from 53.38 to 55.93. A [separate reply](https://openreview.net/forum?id=m6tf9gModK&noteId=rQ9My1BxYt) says the FlatQuant test used gradient-based block fitting. That changes both the starting checkpoint and how the correction is learned. Keep the fitting algorithm constant before attributing the difference to a stronger baseline.

A second issue is **which part of the gain needs explaining**. On the fixed WUSH checkpoint, diagonal scaling alone reaches 0.38533 KL and 55.60 MMLU. It accounts for about 70% of the KL reduction and 87% of the MMLU point gain. Predict the incremental value of channel mixing over that cheaper fit. [The manuscript and reply report distinct refitting experiments](readings/d/m6tf9gModK.md).

One clue comes from training. [TWIST's authors](https://openreview.net/forum?id=B89z3BkMJN&noteId=cMRf0nuoqu) report that replacing learned transforms slightly reduced local error size while making old and new error directions nearly orthogonal. The loss cost attributed to the direction change across all transforms rose from 0.3 to 13 millinats between 8% and 71% of training. Later layers could have adapted to the old errors. PTQ can have a related dependency if downstream blocks have already been calibrated against a quantized prefix. The training result does not establish this transfer.

**A four-way intervention.** Cache full-precision output and two errors, old and new, on the same block inputs. Replay the downstream model with each direction at each of the two norms. Omit zero vectors from the direction swap and report their share. These synthetic outputs diagnose the mechanism. Only the actual checkpoints can establish a deployment win.

Repeat before and after fitting the downstream blocks. If a direction penalty appears only after fitting and vanishes on refitting, the order of calibration matters. If it appears equally with the untouched downstream model, test the readout's sensitivity to direction. If size explains almost all variation on held-out blocks, keep the cheaper MSE rule. See [reconstruction](../core/reconstruction.md).

## 5. Is sequence length the right measure of accumulated damage?

> Quantization errors tend to accumulation over time across tokens as well, which is particularly relevant in long-context reasoning settings.

[Reviewer CZae, GlowQ](https://openreview.net/forum?id=kVojSLUcvS&noteId=Lnp68c0nsF) · ICLR 2026, accepted · [Human-led estimate 60% · substantive](readings/c/kVojSLUcvS.md#reviewer-evidence)

> Does Equation (2) describe an analysis with fixed updates, or does it represent the actual error between independently executed FP32 and quantized models?

[Reviewer RwJP, Preserving Updates in Low-Bit Recurrent State Quantization](https://openreview.net/forum?id=ZnHqRTCr2K&noteId=91axr9gXWO) · ICLR 2027, rejected · [Human-led estimate 80% · substantive](readings/c/ZnHqRTCr2K.md#reviewer-evidence)

The first statement offers an intuition. The second identifies a hidden assumption in the measurement. Once a rounded state changes a future update, summing local rounding errors can miss correction as well as amplification.

Three experiments that sound similar answer different questions.

| Intervention | What was observed | What remains unresolved |
|---|---|---|
| [GlowQ changed input context](https://openreview.net/forum?id=kVojSLUcvS&noteId=pIuzSjegMp) | W4A8 trailed FP16 on LongBench by 1.61 points at 4K and 1.21 at 8K. | Longer prompts do not isolate the effect of generating more tokens. |
| [Preserving Updates reran the reference recurrence](https://openreview.net/forum?id=ZnHqRTCr2K&noteId=srkgIuNAKM) | At 4K, Gated DeltaNet's reported gain from correlated rounding errors fell from 18 to 11 when the reference computed its own updates. The INT4 perplexity gap still grew from 5.3 at 1K to 55.6 at 8K. | Corrective feedback changes the magnitude. Substantial accumulation can survive. |
| [STEPQuant isolated a single error and also rounded repeatedly](https://openreview.net/forum?id=OoetS6pSkM&noteId=17kF87Uwmj) · accepted, 2027 | On Qwen3.8-27B with STEPQuant at six bits, mean readout error at steps 129–1,024 was 4.2% of step one. Under forced decoding the excess log-loss slope was 0.00018 per 1K tokens versus 0.058 for uniform INT6. | The single-error table has no uniform INT6 row. The slope difference alone cannot identify its cause. |

**The alternative predictor is the lifetime and alignment of errors.** In the scalar example eₜ = a eₜ₋₁ + rₜ, an isolated error decays as a raised to the number of steps. With a = 0.99, independent zero-mean errors of unit variance eventually give a root mean square near 7.1. A constant error of +1 gives a limiting error of 100. Single-step squared errors are identical. The difference is how often they point the same way. A real recurrent layer can also change a with the input.

**What would settle it.** Hold token prefixes fixed. Inject a single rounding event, then a train of events, then replay the recorded errors with independently randomized signs. Use the sign experiment only as a diagnostic because it breaks the natural relation between state and rounding. Track readout error by lag, divergence from an independently advanced reference, and the proportion of proposed updates rounded back to the old value. Finally allow the model to generate and measure task success.

If sign randomization removes the long-horizon penalty, test a rule that protects repeatedly lost updates. If isolated events dominate instead, protect positions whose influence lasts. If only free generation fails, examine changes in sampled prefixes or stopping behavior before redesigning the state format. See [reasoning](../core/reasoning.md).

## 6. If decoding is memory-bound, which bytes are worth removing?

> Since LLM decoding is often memory-bandwidth-bound, the practical advantages of elastic activation quantization over weight-only quantization remain unclear.

[Reviewer j1jF, PrismQ](https://openreview.net/forum?id=sF70kBTBO3&noteId=PbwvVP8HKa) · ICLR 2027, rejected · [Human-led estimate 60% · substantive](readings/d/sF70kBTBO3.md#reviewer-evidence)

> It follows directly from the different roofline regimes of prefill and decode.

[Reviewer uktw, Disaggregated Quantization](https://openreview.net/forum?id=pBIUl16cPA&noteId=upRSi0jYmt) · ICLR 2027, accepted · [Human-led estimate 70% · substantive](readings/d/pBIUl16cPA.md#reviewer-evidence)

The same premise supports skepticism about spending bits on activations and enthusiasm for different formats in different phases. Both are defensible. In single-request decoding, each step can stream a large fraction of the model to produce one token. At larger batches those weights can serve many sequences. Each sequence generally still needs its own cache.

**Separate capacity, traffic and time.** [PrismQ's reply](https://openreview.net/forum?id=sF70kBTBO3&noteId=VBOMRjBVuD) reports that W8A8 on Llama 2 7B at batch one reduced sampled peak GPU memory from 13,820 to 7,654 MiB while decode throughput fell from 58.491 to 53.418 tokens per second. This comparison with FP16 changes both weights and activations. It cannot isolate activation quantization. In contrast, the [accepted SGA-Sparse reply](https://openreview.net/forum?id=9UjCKdjvkl&noteId=oPVD4tGByj) measured dense BF16 decoding at 77% of peak bandwidth on A100 for Llama 3.1 8B. The full sparse generation path gained 2.90× over dense BF16 and 1.25× over dense W4. The stronger baseline substantially changes the reward for further engineering.

An especially instructive boundary emerged when [a reviewer asked ReplaySSM](https://openreview.net/forum?id=8bCJW8E9CL&noteId=bxZy5iwybb) where attention would overtake recurrent state traffic. The [authors' calculation](https://openreview.net/forum?id=8bCJW8E9CL&noteId=55smK2ICOJ) for one hybrid model gives 320 MiB of recurrent state traffic per sequence and 4 KiB of attention cache traffic per context token. Equality occurs at **81,920 tokens**. With eight draft tokens verified together, their conventional recurrent baseline moves the state nine times instead of twice. Under the same cache-read assumption, equality shifts to **368,640 tokens**. These are traffic estimates. The [chair of the rejected submission](https://openreview.net/forum?id=8bCJW8E9CL&noteId=wrGFwI6prM) emphasized the smaller benefit at long context and small batches.

**What would settle it.** Predict which of weights, cache and recurrent state dominates by batch, context and verification length. Before building a mixed-format scheduler, run each available fixed format at points on either side of the predicted crossover. Record bytes transferred from device memory, time spent unpacking, peak live allocations and accepted tokens per second. Include rejected draft work in time. Hold the output-quality requirement fixed.

If the fastest format changes within decode and the gain exceeds conversion and residency costs, phase alone is too coarse a choice. If traffic crosses but the best format stays fixed, kernel efficiency or a different bottleneck dominates. This is a reason to defer a scheduler.

## A harder question for any efficiency claim

> Preserving the persistent storage budget does not imply low construction overhead.

[Reviewer jx5E, TraceKV](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=5GKqf8YV1q) · ICLR 2027, rejected · [Human-led estimate 70% · substantive](readings/batch-007/qSAFcuWbeQ.md#reviewer-evidence)

> The reported trajectory differences should also be interpreted against the variability of repeated FP16 runs.

[Reviewer aCSR, KVarN](https://openreview.net/forum?id=lOAjZwcSJk&noteId=UYiMOimnXe) · ICLR 2027, rejected · [Human-led estimate 70% · substantive](readings/batch-006/lOAjZwcSJk.md#reviewer-evidence)

**Can the method still help at the point where it becomes affordable?** A method that pays once per prompt can look appealing for long answers. That inference needs two curves on the same horizontal axis. As the answer length grows, how quickly does the extra cost per token fall? How long does the improvement last?

TraceKV uses the first 32 reference tokens in a new diagnostic to choose how to reconstruct the prompt cache. A cumulative measurement at token 128 keeps all the early gains in the sum. Instead, subtract the cumulative divergences at two endpoints **within each method**, then divide the two increments. A ratio below one favors the new method. The [authors' held-out windows](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=vsKEdnEDKt) give the following geometric-mean ratios against independent KVarN on 24 math prompts per model. The same reply reports separate timing measurements at batch one with 1,024 input tokens.

| Model | Tokens 33–64 | Tokens 65–128 | Extra wait for first token | Extra time for 512 outputs |
|---|---:|---:|---:|---:|
| Qwen3-4B | 0.680 | 1.048 | 5.72 s | 5.71 s |
| DeepSeek-8B | 0.858 | 0.998 | 5.26 s | 5.25 s |

The shorter window demonstrates transfer beyond the data used for selection. The next window gives little evidence of a continuing reduction. The [chair](https://openreview.net/forum?id=qSAFcuWbeQ&noteId=Lmw97WJ1gY) connected the fading improvement with the need for long generations to spread the startup cost. The absolute wait barely changes. A user could still value an early improvement if it prevents a consequential wrong turn. Test that possibility with free-running continuations and record when the first consequential error occurs. [What was fitted and what was held out](readings/batch-007/qSAFcuWbeQ.md)

**What if the intervention changes how much work the user needs?** In [KVarN's own discussion](https://openreview.net/forum?id=lOAjZwcSJk&noteId=hGFRoCkGpe), fixed-length throughput beats FP16 by 7.4% at concurrency eight. A separate agent evaluation shows why translating that percentage directly into time saved would be risky. Average task completion is close within three-run uncertainty (48.2% versus 47.4%). Tool error responses rise from 12.0% to 15.6%, mean generation grows by 437 tokens, and mean interaction time rises from 160.1 to 174.9 seconds. The method still completes more tasks than either cheaper two-bit competitor. The authors did not measure how often two FP16 runs follow the same trajectory. [Which comparisons were repeated](readings/batch-006/lOAjZwcSJk.md)

Use a replay with identical work to price each operation. Then let the system choose when to stop, including failures, retries and tool calls. Compare elapsed time per assigned task and total elapsed time divided by successes. For the three-run means above, the latter works out to roughly 332 versus 369 seconds. That ratio charges failed tasks to the operating budget. It differs from mean latency conditioned on success, which the table cannot recover.

## When can a more carefully matched comparison become less useful?

> Could the authors clarify how much each change affects KVzip's accuracy?

[Reviewer DFvD, ByteKV](https://openreview.net/forum?id=seKHg9ZiYL&noteId=ug4oYVQ1ru) · [Rejected](https://openreview.net/forum?id=seKHg9ZiYL&noteId=dDrRAOI4iF) · [Human-led estimate 70% · substantive](readings/batch-007/seKHg9ZiYL.md#reviewer-evidence)

Suppose you want to know whether training a reader to use a compressed cache helps. Freeze the selector, the number of retained entries, their positions and precision, then compare the trained and untrained readers. This is a good experiment. Now suppose you want to know whether to replace a working system with the trained reader. Can you use that same control?

In [ByteKV](readings/batch-007/seKHg9ZiYL.md), a reviewer noticed that a 16-bit comparator performed very differently in two tables. The reviewer suspected generation limits or the policy for protecting recent tokens. The [authors checked the settings and added intermediate conditions](https://openreview.net/forum?id=seKHg9ZiYL&noteId=XwhC9X5Nki). On 6,500 RULER examples at nominal 10% storage on Llama-3.1-8B, the two reported tables already used the same generation limits.

| Frozen 16-bit system | Score | Change from the preceding row |
|---|---:|---:|
| Original KVzip, global allocation, protect first four | 90.50 | — |
| Also protect the last 32 | 90.14 | −.36 |
| Also require equal counts in each layer and KV head | 34.44 | −55.70 |
| Also switch implementation | 33.22 | −1.22 |

The missing variable was **where the slots could go**. At four bits under the equal-count policy, adaptation improved 79.86 to 86.97. It was worth 7.11 points within that system. The original 16-bit method still led the adapted one by 3.53. The [chair](https://openreview.net/forum?id=seKHg9ZiYL&noteId=RpxOCvzZh3) wanted adaptation under native allocation too. The authors say the allocation switch affected KVzip specifically. The other four selectors already used equal counts.

**How to test the stronger counterclaim.** Perhaps adaptation repairs an artificial handicap. Run the frozen and adapted four-bit pair again with global allocation, matching actual stored bytes and freezing positions within each pair. Compare the new training gain to 7.11. A near-zero gain would support the handicap explanation. A comparable gain would support a more general benefit. Crossing 90.50 is a separate question about replacement. Run the same design whenever a common pipeline takes away a competitor’s choice of preprocessing, search space, stopping time or allocation.

## Does a better importance score add any information?

> Under the paper’s single-expert request model, all effective weights reduce to one, so the proved amplification does not carry over.

[Reviewer 53FC, Fragility-Aware Adaptive Routing](https://openreview.net/forum?id=Th5k7KD4ZB&noteId=n5wDLcyvXc) · ICLR 2027, rejected · [Human-led estimate 70% · substantive](readings/batch-004/Th5k7KD4ZB.md#reviewer-evidence)

> Does FWP beat plain prompt NLL from the same prefill in Table 4?

[Reviewer HJBK, Fragility-Aware Adaptive Routing](https://openreview.net/forum?id=Th5k7KD4ZB&noteId=Obzhz01Ppp) · ICLR 2027, rejected · [Human-led estimate 80% · substantive](readings/batch-004/Th5k7KD4ZB.md#reviewer-evidence)

The attractive premise is that an otherwise difficult token should count even more if it went through a fragile expert. It could matter a great deal. But consider a request whose tokens all use the same expert. Multiply all token weights by 20, then normalize their mean to one **within that request**. The score cannot move. A proof about weighting **across requests** can still be true. It simply answers a different question.

For token losses ℓ and raw weights w of positive mean, the score is

    mean(wℓ) / mean(w) = mean(ℓ) + cov(w,ℓ) / mean(w).

Here covariance uses the token count as denominator. Everything the new weighting can contribute beyond ordinary mean loss is in the last term. The [authors agreed](https://openreview.net/forum?id=Th5k7KD4ZB&noteId=gOkoPbLBr0). This gives us a sharper hypothesis. The within-request association between expert weights and token losses predicts future damage, even after accounting for the losses and prompt length already available.

[The late reply](https://openreview.net/forum?id=Th5k7KD4ZB&noteId=TuhI3FjWsx) corrects which information the original table used. It then compares predictors using the same four-bit prompt pass. Lower mean squared error is better.

| Information supplied | Error | Effect of adding expert weighting |
|---|---:|---:|
| Ordinary negative log likelihood | .00465902 | |
| Same plus weighted feature | .00421480 | 9.5% lower |
| Ordinary negative log likelihood and length | .00258213 | |
| Same plus weighted feature | .00265621 | 2.9% higher |
| Same plus time-aligned weighted feature | .00259173 | 0.4% higher |

The reviewer asked for a simple baseline and the authors went one variable further. **The cheap variable changed the answer.** The table weakens the case for added predictive value here. Without uncertainty on those small differences it cannot establish that the feature hurts. In a longer balanced run the simpler predictor also won on throughput, while the weighted policy delivered a better 95th-percentile time to first token. [HJBK acknowledged the result](https://openreview.net/forum?id=Th5k7KD4ZB&noteId=UqzlhuGqoX) and kept the rating. [The full exchange](readings/batch-004/Th5k7KD4ZB.md) also changes the hardware comparison.

**Where to look for a reversal.** Prespecify a split by within-request variation in expert weights. Shuffle the weights among tokens inside each request, preserving their distribution and the original loss and length. Compare all three predictors on held-out requests and test whether the unshuffled feature earns its cost specifically in the high-variation group. Compare routing decisions near the quality boundary as well as prediction error. One consequential reversal there could be worth more than many small improvements on requests routed identically.

## Should we repair the module that breaks most badly?

> What specifically does Module-MSE preserve that GPTQ does not?

[Reviewer exzE, What Must Quantization Preserve in Latent World Models?](https://openreview.net/forum?id=3VSa1Kx7HD&noteId=88CHapKXaY) · [Human-led estimate 60% · substantive](readings/batch-008/3VSa1Kx7HD.md#reviewer-evidence)

A planner ranks action sequences by how close their predicted outcomes come to a goal. There are two places to make a bad decision. The encoder can supply a bad starting state, or the predictor can move it in the wrong direction. Which should receive the next hour of calibration?

The [authors' swaps](https://openreview.net/forum?id=3VSa1Kx7HD&noteId=KDMXhVchjW) reverse the recommendation on DINO-WM PushT at four bits. Rounding the encoder alone with the predictor in full precision reverses 45.21% of the candidate pairs. Rounding only the predictor reverses 17.00%. Now start from an already competent implementation and ask what the proposed method can still fix.

| Encoder | Predictor | Pair inversions | Reduction from both GPTQ |
|---|---|---:|---:|
| GPTQ | GPTQ | 16.90% | — |
| Module-MSE | GPTQ | 15.80% | 1.10 points |
| GPTQ | Module-MSE | 12.97% | 3.93 points |
| Module-MSE | Module-MSE | 10.46% | 6.44 points |

The predictor buys over three times the reduction at this starting point. The joint gain exceeds the sum of the two isolated gains by another 1.41 points. Those are differences on a fixed set of candidate pairs. A planner that generates new candidates after each choice can respond differently. Neither comparison establishes savings per hour unless the two repairs cost the same.

[exzE raised the rating](https://openreview.net/forum?id=3VSa1Kx7HD&noteId=vL3F5TZODc). A [different reviewer](https://openreview.net/forum?id=3VSa1Kx7HD&noteId=ZAQ5Q6UXlw) asked how much the *whole module* mattered. Holding the rounding recipe fixed, [layer, block and module calibration](https://openreview.net/forum?id=3VSa1Kx7HD&noteId=dOLlsk1j0i) gave 41%, 74% and 75% planning success. Most of that gain was available one step earlier. [EJu2 raised soundness while holding the overall score](https://openreview.net/forum?id=3VSa1Kx7HD&noteId=3Oe58XwUxJ). The [chair](https://openreview.net/forum?id=3VSa1Kx7HD&noteId=IRB2wQqM5z) still questioned the increment over block reconstruction and the reliance on one calibration run.

**Use this when choosing an experiment.** Measure isolated damage from full precision, the attainable repair from your best existing baseline, and the joint repair. The first tells you where the system is vulnerable. The second allocates the next experiment. The last tells you whether to keep testing components together when their individual gains are small. [Full reading and an open test with multiple goals](readings/batch-008/3VSa1Kx7HD.md).

## Should the expensive computation always come last?

> Under the fixed number of total loops and the 8-bit (high-precision) loops, I wonder how final accuracy differs across the positions of 8-bit loops.

[Reviewer LXVH, A Tilted Bowl Is Not a Slippery Slope](https://openreview.net/forum?id=zaBYeZd24c&noteId=ZEAQUdpZrt) · [Human-led estimate 80% · substantive](readings/batch-015/zaBYeZd24c.md#reviewer-evidence)

Suppose repeatedly applying rounded weights pulls a solver toward the wrong answer. Spending high precision at the end might repair that displacement. There is also a reason to spend it early. Some problems have several plausible solutions and an early choice can decide which one the solver approaches. A test of these explanations can use exactly the same number of calls to each version of the model.

The [authors fixed 16 cheap and eight 8-bit loops](https://openreview.net/forum?id=zaBYeZd24c&noteId=Dlp4RVc3mG) on 1,000 Sudoku-Extreme problems. These are three of the five collapsed configurations they retested.

| Model and cheap format | 8-bit first | 8-bit last | Last minus first |
|---|---:|---:|---:|
| MLP w4t | 8.7% | 69.3% | +60.6 points |
| MLP w3c | 60.9% | 67.8% | +6.9 points |
| HRM w2g32 | 47.6% | 41.7% | −5.9 points |

Late precision won four of the five. On four surviving formats, the orders were within one point. The exception identifies a setting worth investigating. It cannot by itself separate architecture from format. Move the high-precision window through the run and continue each resulting state under the same cheap map. Record when a rescued answer is subsequently lost. A rescue that persists long after the expensive computation has ended is evidence that the starting trajectory matters.

A [second reviewer](https://openreview.net/forum?id=zaBYeZd24c&noteId=uLVFMnmdWf) asked whether storing both models pays. In a **different** [20-cell comparison with halting](https://openreview.net/forum?id=zaBYeZd24c&noteId=d3WJpurdmr), static four-bit weights achieved 80.2% versus 74.5% for the controller, used 37.4 versus 39.8 bits read per weight per puzzle and stored 4 versus 11.55 bits per weight. This is a good reason to study the ordering effect even if you would skip the controller. The [chair](https://openreview.net/forum?id=zaBYeZd24c&noteId=8gB3pknnXr) describes disagreement after positive recommendations. [Full reading](readings/batch-015/zaBYeZd24c.md).

## Can we control a phenomenon we still cannot explain?

> Without these, "MAs disappear" cannot be separated from "the layer is broken."

[Reviewer d89D, Where Massive Activations Come From](https://openreview.net/forum?id=ETM5cVneOg&noteId=f3DWjTo8iA) · [Rejected](https://openreview.net/forum?id=ETM5cVneOg&noteId=ibVH6pC65X) · [Human-led estimate 70% · substantive](readings/batch-032/ETM5cVneOg.md#reviewer-evidence)

Suppose a layer takes thousands of inputs and writes one extreme output. You can lower that output by editing its row whatever the inputs were. Did a small number of special input directions cause it? That prediction has to survive **without** editing the row.

The [review exchange](https://openreview.net/forum?id=ETM5cVneOg&noteId=JuIrjl2AOn) is unusually informative because a dimensional error revealed that the multi-layer intervention was on the output side. The [authors](https://openreview.net/forum?id=ETM5cVneOg&noteId=vBnIcRdtIx) also ran a control matching the size of changes in layer outputs while protecting the target direction. The controls degraded perplexity and hardly changed the original peak. The partial targeted edit reduced the peak by roughly 25–48% with much smaller perplexity costs. Those effects can be separated.

Now ask the proposed explanation to reconstruct the original peak from the first twenty singular components. Relative error at the affected coordinate on strong events averages under 1% in one model and 88% in another. A simple thought experiment explains the gap. If 100 equal contributions all have the same sign, the first twenty show perfect sign agreement yet miss 80% of the total. The [chair](https://openreview.net/forum?id=ETM5cVneOg&noteId=YiU8GgQiZY) drew the line here.

For PTQ, a protected channel that restores accuracy can be useful even if its importance score rests on a mistaken explanation. Test the proposed cause with a prediction made on untouched data. Then test the intervention at fixed cost and inspect both the old outlier and the new maximum. They need not occupy the same coordinate. [Paper and evidence](readings/batch-032/ETM5cVneOg.md).

## Could a less reliable search find a better model?

> Have you tested its false-acceptance rate when the true means are equal?

[Reviewer knFb, Measure First](https://openreview.net/forum?id=VuzgEFCuwx&noteId=7xGYFtbKVv) · [Rejected](https://openreview.net/forum?id=VuzgEFCuwx&noteId=twiB0QpYeh) · [Human-led estimate 70% · substantive](readings/batch-036/VuzgEFCuwx.md#reviewer-evidence)

A single noisy score often promotes the wrong candidate. The tempting inference is that a stricter decision at every step must lead to a better final model. The relevant comparison depends on how many proposals you can afford and whether you want to **discover** a good candidate or **estimate** its advantage.

First check the target. The [authors replaced 480 training runs](https://openreview.net/forum?id=VuzgEFCuwx&noteId=9gcOjtTUor) after finding the next-token shift missing in both training and validation. The reported spread across conditions shrank from 13.2-fold with an outlier excluded to 3.7-fold. The claim that the optimized proxy ran backwards was withdrawn. A low correlation remained. Repetition can characterize the wrong experiment very precisely.

Now set a real null. Shifting one pool of observations preserves its variance. Comparing two real optimizers changes both variance and mean. [The reply](https://openreview.net/forum?id=VuzgEFCuwx&noteId=LBMsEQ96wR) instead centers each pool separately and draws five samples from each. The nominal 5% Welch test falsely advances 4.7% on average but 7.3% in the worst same-task comparison. The [other reply](https://openreview.net/forum?id=VuzgEFCuwx&noteId=vwys8afiMD) reports 53% of simulated 100-decision null loops accept at least one change even with Welch. The history of the incumbent matters. Treating these as 100 independent tests at 5% would imply 99.4%, a different experiment.

In the authors’ simulated streams, one-run selection could deliver **more true gain** while overstating its size by about 4.6-fold. This is a concrete alternative to arguing over which test to mandate. Give each search policy the same training budget. Charge for rejected candidates and for remeasuring the incumbent. Keep the final candidates hidden from a common confirmation budget until search stops. Rank policies by fresh paired performance, the overstatement in the search log and the chance of landing below the starting model. Make the candidate stream richer in bad changes and repeat. Aggressive exploration may win the first comparison and lose the last. [Corrected figures and measurement caveats](readings/batch-036/VuzgEFCuwx.md)

## What if spreading an outlier further makes things worse?

> In integer quantization, group-wise quantization is often required as well. Why does combining it with a rotation transform not harm accuracy.

[Reviewer i2rU, Block Rotation](https://openreview.net/forum?id=UAarpRAiVN&noteId=N1atQeV34N) · [Rejected](https://openreview.net/forum?id=UAarpRAiVN&noteId=Gm3li1Y2f5) · [Human-led estimate 70% · substantive](readings/batch-047/UAarpRAiVN.md#reviewer-evidence)

Try to break the premise of the question. If global rotation fails specifically because scales are powers of two, removing that restriction ought to remove the failure. The [reply](https://openreview.net/forum?id=UAarpRAiVN&noteId=E9U4aJpIif) gives a stronger result than this explanation predicts. In the integer experiment with FP16 scales on Llama 3.2 1B, global rotation improves perplexity from 21.56 to 20.66 at group size 128. It hurts at 64 (15.76 to 17.97) and 32 (13.56 to 15.28). The special scale format is unnecessary for a reversal.

> Could the authors provide results or ablations showing how performance varies for block sizes of, for example, 16 vs 32 vs 64 channels?

[Reviewer cxUC, Block Rotation](https://openreview.net/forum?id=UAarpRAiVN&noteId=Uawh9OoXRs) · [Rejected](https://openreview.net/forum?id=UAarpRAiVN&noteId=Gm3li1Y2f5) · [Human-led estimate 60% · substantive](readings/batch-047/UAarpRAiVN.md#reviewer-evidence)

The [second experiment](https://openreview.net/forum?id=UAarpRAiVN&noteId=zzIfv5UxtF) varies two widths independently. Read across each row for the best perplexity.

| Quantization group | Rotate 16 | Rotate 32 | Rotate 64 | Global |
|---:|---:|---:|---:|---:|
| 16 | **12.28** | 17.15 | 19.46 | 12.71 |
| 32 | 17.33 | **11.95** | 16.19 | 12.78 |
| 64 | 18.02 | 15.35 | **11.96** | 12.94 |

**The losing cells distinguish two explanations.** A rotation over 16 channels also keeps energy inside each aligned group of 32. It loses even to global rotation. Containment alone is insufficient. Try keeping both widths at 32 while offsetting the rotation boundaries by 16. A penalty would support alignment at fixed mixing width. Little change would send us back to which channels mix and where scale codes change. Repeat with compensation turned off since the [same global transform can change sign when the estimator changes](readings/batch-047/UAarpRAiVN.md).

For a broader research program, look for methods that trade lower peaks in one part of a tensor for a larger area exposed to error. Count losses in the previously quiet groups separately. A lower maximum can hide more total damage.

## When is the shorter benchmark harder?

> If you are not inclined to measure the 128K RULER, you can opt for shorter ones, such as the 32K or 64K RULER.

[Reviewer KmJZ, Locret, follow-up](https://openreview.net/forum?id=CkCFoN3j4s&noteId=Js2mxHBynt) · [Rejected](https://openreview.net/forum?id=CkCFoN3j4s&noteId=qhmHbeHBhF) · [Human-led estimate 80% · substantive](readings/batch-054/CkCFoN3j4s.md#reviewer-evidence)

The paper asks whether a small GPU can handle a long prompt by predicting which past information will matter. The [ten-million-token test](https://openreview.net/forum?id=CkCFoN3j4s&noteId=jBdjZwuGNm) gives 100% success on a conspicuous target. In [a separate test](https://openreview.net/forum?id=CkCFoN3j4s&noteId=cPvSl9D8n9), even with training examples collected for RULER, the method scores 94 on Simple-1 and 4.08 on MultiKey-2. The full-attention references, 98.6 and 65.2, come from the benchmark repository. These are clues to a failure mode across different settings. The numbers do not estimate a causal effect of shortening context.

**A prediction to risk.** Once a prompt is long enough to force decisions, the number of equally plausible future questions may matter more than its length. Imagine N independent records with random values, a system that keeps exactly b of them before the question arrives, and a uniformly random question. The probability it kept the requested record is b/N. Adding a million recognizable filler tokens need change nothing. Doubling N halves retention. This calculation assumes literal selection, no hints about the question and no redundant encoding. A learned cache can violate those assumptions.

**How to lose the bet.** Fix budget and model. Cross length with candidate count. Ask for different records from copies of the same frozen cache. Repeat with the query supplied before compression, then insert unrelated turns. If lengths predict the decline at fixed N while prior knowledge of the query gives no recovery, look first at position handling and the eviction schedule. If the failures track N and advance knowledge rescues them, report which decisions were irrevocable. [KmJZ's earlier message](https://openreview.net/forum?id=CkCFoN3j4s&noteId=y4b6Y8af9c) also gives a practical reason to shorten the test. Let a competitor run its ordinary algorithm where both fit. Retain a separate maximum-length test for the device claim.

The [chair](https://openreview.net/forum?id=CkCFoN3j4s&noteId=pFIhkMcuWY) explicitly weighs the exchange. The [reading](readings/batch-054/CkCFoN3j4s.md) separates the revised manuscript from evidence that remained in the discussion.

## What if a reviewer’s apparently irrelevant control is the most useful experiment?

> I am also curious why weight quantization is included in Table 2.

[Reviewer Nu8g, Second-order optimization in learned image compression](https://openreview.net/forum?id=u8QXExmfgq&noteId=L3nOIElmEF) · [Rejected](https://openreview.net/forum?id=u8QXExmfgq&noteId=7rjZ5JVbgy) · [Human-led estimate 70% · substantive](readings/batch-052/u8QXExmfgq.md#reviewer-evidence)

The authors observe fewer activation outliers after changing the training optimizer. The [reply](https://openreview.net/forum?id=u8QXExmfgq&noteId=TYcQuBAPVw) clarifies that AdaRound handles weights and a dynamic per-channel quantizer handles activations. It also says they removed the weight-only column to focus on deployment. Put it back. **An experiment that deliberately misses the intended deployment can tell us what produced a deployment gain.**

[The remaining table](https://openreview.net/pdf?id=u8QXExmfgq#page=9) reports that eight-bit weights and activations increase bitrate at matched quality by 7.67% with Adam and 5.96% with SOAP on ELIC. The difference of 1.71 points is useful to an implementer. How much comes from suppressing activation outliers?

| Hold the training checkpoint fixed and change precision | What to inspect |
|---|---|
| W8A32 | Weight error on real inputs. Even perfect activation precision leaves (W−Ŵ)X, which can depend on outliers. |
| W32A8 | Activation rounding in isolation. Do channels with smaller within-channel range relative to signal actually improve? |
| W8A8 | Joint damage and interaction. Do learned weight decisions compensate for or amplify activation errors? |

Anchor each penalty to its own floating model at common quality targets. Freeze the rounded weights when adding activation error, then refit with quantized inputs to measure adaptation separately. If the gain is already present in W8A32, attributing the whole difference to *activation rounding* would be untenable. If it appears only in W8A8, start by testing interaction. Changing a channel’s scale can strongly alter cross-channel kurtosis while leaving its own relative min–max error unchanged.

> using the default setting of SOAP with precondition frequency=10 directly can cause rapid training crashes

[Reviewer 8Sdb, same paper, follow-up](https://openreview.net/forum?id=u8QXExmfgq&noteId=cnhXENgDOi) · [Rejected](https://openreview.net/forum?id=u8QXExmfgq&noteId=7rjZ5JVbgy) · [Human-led estimate 80% · substantive](readings/batch-052/u8QXExmfgq.md#reviewer-evidence)

This reviewer reports trying the optimizer elsewhere. The [authors’ answer](https://openreview.net/forum?id=u8QXExmfgq&noteId=CRvQRPC6PO) describes numerical changes relative to the upstream code. Before comparing optimizers, test the original and modified implementations at the same refresh interval. The [reading](readings/batch-052/u8QXExmfgq.md) shows why small-batch and longer-training controls strengthen the empirical result while the explanation in terms of aligned gradients remains open.

## Can the best possible evaluator miss a perfect dependency?

> Why AE-MMD has a high Covariance Ratio but low number of MIG or SAP?

[Reviewer F6R6, Sculpting Latent Spaces With MMD](https://openreview.net/forum?id=zMAIP3FZ6g&noteId=bU08NnCXLE) · [Rejected](https://openreview.net/forum?id=zMAIP3FZ6g&noteId=wsLJLGvkhq) · [Human-led estimate 70% · substantive](readings/batch-052/zMAIP3FZ6g.md#reviewer-evidence)

One metric asks whether coordinates move together. The others ask how well coordinates recover named factors. Rotating a spherical Gaussian preserves its distribution while mixing the axes that meant something to us. [Reviewer 28ua](https://openreview.net/forum?id=zMAIP3FZ6g&noteId=WbJZ4AKWDC) pushes further. If a regressor trained to predict a missing coordinate fails, what can the evaluator conclude? A weak adversary can give a useful training signal. A claim of statistical independence demands a test of what the adversary could miss.

**Try to fool the best possible regressor.** Choose a magnitude R uniformly from {1, 2} and two independent fair signs S and T. Set X = SR and Y = TR. List the eight equally likely outcomes. For every X, the possible Y values are equally far above and below zero. So the best squared-error prediction of Y given X is zero, exactly as good as ignoring X. Reverse the roles and the same holds. Both population R² values are zero, even though |X| reveals |Y| perfectly. Repeat this experiment a million times and the blind spot remains.

**A cheap challenge for an evaluation paper.** Give the metric a positive control it should detect, a shuffled null and a dependence that survives while conditional means stay fixed. Here a regressor predicting squared coordinates succeeds instantly. That new probe has blind spots too. Treat a reproducible positive as evidence against independence, and label a negative by the family of alternatives tested. [The rebuttal](https://openreview.net/forum?id=zMAIP3FZ6g&noteId=S4qhpVAXtx) reports catching structure missed by a training adversary. The same challenge applies to its replacement. [Worked case and the cost of changing the prior](readings/batch-052/zMAIP3FZ6g.md) · [Executable example](../checks/research.py)

## What if the critic who denies novelty has found the strongest contribution?

> I interpret your proposal as a new quantized inference pipeline, which is fundamentally different than a new quantization paradigm.

[Reviewer FprC, QSpec, follow-up](https://openreview.net/forum?id=RCiwz7WqUU&noteId=Frcn8UBnlO) · [Rejected](https://openreview.net/forum?id=RCiwz7WqUU&noteId=4pJLIjDszv) · [Human-led estimate 80% · substantive](readings/batch-056/RCiwz7WqUU.md#reviewer-evidence)

Write down what changes if you grant the reviewer the whole point. No new quantizer. A generator too unreliable to serve by itself can still *propose* answers efficiently because a stronger version with the same weights checks them. Memory sharing matters most when several requests compete for space. Now the obvious rival is someone who already paid for a specialized draft model. The [first reply](https://openreview.net/forum?id=RCiwz7WqUU&noteId=RvB5FmVFZp) argues that such rivals are too memory-hungry to require testing. The [second reply](https://openreview.net/forum?id=RCiwz7WqUU&noteId=v8yA92Ikxp) does the test.

| GSM8K, one A100, reported throughput | Batch 1 | Batch 8 | Batch 16 |
|---|---:|---:|---:|
| Direct W4A16 | 38.4 | 111.0 | 170.2 |
| EAGLE with FP16 draft | 50.0 | 135.2 | Out of memory |
| Shared-weight QSpec | 33.0 | 156.5 | 239.3 |

The shared design loses even to direct decoding for a single request. At eight it beats EAGLE on five tasks, with MATH going the other way by 0.4. At sixteen the competitor still fits on three tasks. The evidence supports a workload-dependent decision. Repeated copies of this table in other replies supply one observation. Record the chosen draft precision, check output equivalence, and distinguish the reply from the manuscript’s trace replay. [FprC raises the score](https://openreview.net/forum?id=RCiwz7WqUU&noteId=5zRDTd6CaN) while the [chair remains unconvinced](https://openreview.net/forum?id=RCiwz7WqUU&noteId=4QOmR1sswy).

**Try this on the next paper.** Move the novelty claim to the narrowest operation the critic grants. Write the rival that becomes relevant at that level. Find a feasible setting where it ought to win and a constrained one where it ought to lose. A visible crossover can justify the new design even if the original category claim fails. [Table checks and implementation caveats](readings/batch-056/RCiwz7WqUU.md)

## Could the variable missing from a bound be the one to tune?

> can you confirm this applies only to this specific bound?

[Reviewer 6byK, VQ-VAE generalization, question about line 330](https://openreview.net/forum?id=UN94vDiaJv&noteId=wNVTJ6qmyN) · [Rejected](https://openreview.net/forum?id=UN94vDiaJv&noteId=ZwkCeg6EaV) · [Human-led estimate 80% · substantive](readings/batch-056/UN94vDiaJv.md#reviewer-evidence)

The paper derives a bound on the generalization gap with no explicit decoder term. The [reply](https://openreview.net/forum?id=UN94vDiaJv&noteId=ue7XtNjRHX) draws a lesson for where practitioners should concentrate their effort. A strong version of that advice would let us hold the encoder fixed and safely ignore which decoder we train. Try to defeat it without challenging the proof.

Encode every input as the same symbol. Draw n independent fair bits. One decoder always returns ½. Its squared loss is exactly ¼ on every example. Another decoder returns the training mean. Its expected training loss is ¼ − 1/(4n) and its expected test loss is ¼ + 1/(4n). The gaps are zero and 1/(2n), despite the identical representation. A common upper bound allows both.

The report lists many typographical corrections. Reading only those could lead us to dismiss a question that changes the interpretation of the theorem. Conversely, a valuable question here gives no reason to accept every later judgment about a fitted curve. [Full exchange](readings/batch-056/UN94vDiaJv.md) · [Exact finite enumeration](../checks/research.py)

## Can perfect bias correction leave a bias in the opposite direction?

> In general, the expectation of a ratio differs from the ratio of expectations.

[Reviewer pZ43, Quantized Keys Steal Attention](https://openreview.net/forum?id=BDngj01uEj&noteId=lGrytGiTX1) · [Accepted](https://openreview.net/forum?id=BDngj01uEj&noteId=H9g1LHkYqd) · [Human-led estimate 70% · substantive](readings/batch-020/BDngj01uEj.md#reviewer-evidence)

An apparently generic observation has a precise consequence here. Zero-mean noise pushes up expected exponentials. The paper corrects those contributions for cached keys. Now fix the contribution of the uncompressed current chunk at one. Suppose the corrected cached sum takes values ½ and 1½ equally often. Its mean is exactly the clean value one. The clean attention mass is ½. The corrected masses are ⅓ and ⅗, averaging 7/15, **below** ½.

The [authors' derivation](https://openreview.net/forum?id=BDngj01uEj&noteId=52B26NI8Pe) supplies the sign. For a fixed positive current contribution c, the function x/(x+c) is strictly concave. Variation in x survives correcting its mean. [Small calibration trials](https://openreview.net/forum?id=BDngj01uEj&noteId=zSW9ORhn7D) suggest that less correction can sometimes improve fidelity, although estimation error in the first correction is another explanation.

When a paper offers an unbiased intermediate, trace the next nonlinear operation. Construct two states with the right mean, check the sign of the remaining error and predict where it will be largest. In this case, compare diffuse and concentrated attention at the same noise magnitude. [Evidence and remaining controls](readings/batch-020/BDngj01uEj.md) · [Numerical check](../checks/research.py)

## Does the destination tell you how much damage the journey did?

> this comparison matches parameter-error norms rather than the resulting per-step state errors

[Reviewer i9cj, Quantizing Recursive Reasoning Models, follow-up](https://openreview.net/forum?id=9fAgUx2f15&noteId=zwO3KMW6JQ) · [Accepted](https://openreview.net/forum?id=9fAgUx2f15&noteId=brbMUvwh91) · [Human-led estimate 80% · substantive](readings/batch-020/9fAgUx2f15.md#reviewer-evidence)

A recurrent model reuses weights. Quantization therefore presents the same weight error repeatedly. A compelling story is that repeated bias accumulates until the model fails. Three interventions expose how much of that story is actually supported.

1. **Remove the history.** Feed both updates the same clean state. [Propagate one disturbance through clean steps](https://openreview.net/forum?id=9fAgUx2f15&noteId=6cTu5AGGcK). A late error shrinks from 138 to 9.6 on puzzles solved in full precision. A single disturbance need not snowball.
2. **Match the destination.** On one seed, quantizing only the final step or the preceding fifteen yields nearly identical final distances, 153.6 and 153.1. Yet 83.9% versus 12.9% of puzzles are solved. Equal mean distance leaves direction, timing and the distribution of margins uncontrolled.
3. **Match the immediate effect.** Compare repeating one perturbation with drawing fresh ones. The [new test](https://openreview.net/forum?id=9fAgUx2f15&noteId=JkblZUHlaf) yields 4.40% and 4.39% output error per call, then 64.9% and 81.5% solved. This supports a cost of repetition in that regime. [Larger noise matched to the actual low-bit setting](https://openreview.net/forum?id=9fAgUx2f15&noteId=jcSbdFSYtm) can already destroy much of the accuracy without that structure.

The authors withdrew the strong causal account. The result became more useful for choosing a test. Compare fresh errors on common states, isolate the lifetime of a single error and then ask what repeated exposure adds. A reviewer who requests a second, better match after the first reply is showing reasoning we can examine. [Full case and the revised rotation baseline](readings/batch-020/9fAgUx2f15.md)

## How much evidence is there for shared beliefs?

I checked two of the clearest premises against **5,467 official reviews** of submissions with acceptance or rejection decisions in the four-cycle archive. I searched the strengths, weaknesses and questions fields case-insensitively, splitting at a period, question mark, exclamation point or newline. Each row counts unique matching review notes. I read all matches in each row. To see each classification, filter the [review table](screen.tsv) by the `premise` column and inspect `reading`. The [screening script](survey.py) reproduces the two sets of note IDs. These narrow searches establish recurrence of particular language. They cannot measure how many researchers believe something.

| Words in one fragment | Notes | What the matches actually said |
|---|---:|---|
| Whole words *larger model(s)* or *larger LLM(s)* together with *sensitiv*, *robust*, *less affected*, *impacted less* or *easier to quantize* | 8 | Three use a PTQ size advantage as a premise or observation, one reports it as the authors’ explanation, one expects the opposite in training, and three concern other questions. |
| Whole words *4 bit(s)*, *4-bit(s)*, *INT4* or *W4* together with the substring *lossless* or *solved* | 9 | Three invoke a default or solved problem, two describe particular reported results, two question whether evidence supports the claim and two concern exact coding or transmission. |

For the size check, the clearest evidence of a belief moving between fields is a [training reviewer borrowing a PTQ intuition](https://openreview.net/forum?id=pNgyXuGcx4&noteId=MxJIpQcqb1). A [second training reviewer expected stronger outliers at scale](https://openreview.net/forum?id=OEXOAMvsc6&noteId=tLtFJaQGps). A [MoTE reviewer](https://openreview.net/forum?id=lnF1grFlBK&noteId=KPf5tq3biS) treated size as a plausible competing explanation. For four bits, compare a [claim about small models](https://openreview.net/forum?id=hxpbOfBywA&noteId=tqyPc9Zjpv) with a [challenge to perplexity-only evidence](https://openreview.net/forum?id=U3q0Ag8hN4&noteId=oClNMdLMVT). A keyword count would treat all these roles alike.

## What survives a stricter test of who did the reasoning?

Cover an excerpt if the report is below 70% or lacks a substantive assessment. [The stricter reading](readings/reviewers.md) leaves 24 of the 34 quotations in this chapter. This is a stress test on the **source of an intuition**. We can still check a calculation or inspect a reported experiment even if no qualifying reviewer suggested it. A paper's response to a review gives evidence about a claim, without adding another independent vote for the reviewer's belief.

| Question | Qualifying excerpts | What changes if you discard the others? |
|---|---:|---|
| Size | 1 of 4 | Only the reviewer borrowing the PTQ premise for training remains. Drop the claim of several independent experts expecting protection. The SpinQuant ratios still separate absolute quality from damage. |
| Four bits | 1 of 2 | Keep one claim tied to particular benchmarks. The smaller-model counterexample limits its scope. We have no basis for declaring a consensus. |
| Calibration | 1 of 2 | The challenge to the synthetic comparison survives. The necessity of a representative dataset becomes a hypothesis. Test it by changing the directions that separate candidates. |
| Reconstruction | 2 of 3 | The two counterexamples remain. The positive example loses its reviewer endorsement. Test incremental task improvement after cheap diagonal scaling. |
| Length | 1 of 2 | Keep the objection about feedback. Treat accumulation with length as a prediction that needs a measured slope. |
| Traffic | 1 of 2 | Keep the phase distinction. Check the claim about wasted activation effort with a weight-only control. The weight-plus-activation timing cannot answer it. |
| Module repair | 0 of 1 | The reviewer prompt disappears. The 3.93 versus 1.10 point difference follows directly from the authors’ table. Treat it as a case of repair order depending on the baseline. |
| Peak control | 1 of 1 | The matched perturbations still separate peak control from model damage. The proposed input mechanism still needs an independent prediction. |
| Local rotation | 1 of 2 | The integer control survives. The two-width table remains an author experiment, with weaker evidence about who proposed the sweep. |
| Search | 1 of 1 | The null question survives. The benefit of more exploration is conditional on the authors’ simulated streams. | 
| Weight-only control and optimizer stability | 2 of 2 | Both concerns survive. The reported crash motivates replication with the original implementation. | 
| Shorter benchmark | 1 of 1 | Keep the proposed shorter control. The independent-record calculation concerns literal retention. It does not bound semantic compression. |
| Probe power and QSpec novelty | 2 of 2 | The counterexample still defeats the metric. The distinction between changing the quantizer and changing its use remains a separate contribution. |
| Decoder, normalized bias and repeated perturbations | 3 of 3 | All three questions survive. The first two also admit tiny exact examples. The recursion result needs the authors’ controlled tests. |
| Efficiency, matching, importance and loop order | 6 of 6 | The six prompts survive. Their survival cannot generalize an individual result to a new workload. |

The largest change concerns **what other researchers supposedly take for granted**. It is easier to defend a proposal for a decisive experiment than to defend the story that an entire field would be surprised by the outcome. Before spending a month challenging a belief, write down one observation that would change *your own* choice and check whether the opening still matters if nobody else holds that belief.

## Which bets would I make?

Ranked by how much a result could change experimental practice, the strength of the unresolved disagreement and the cost of distinguishing its explanations.

| Rank | Research question | First investment | Reason to stop |
|---:|---|---|---|
| 1 | Does scaling change noise tolerance or the noise induced by the quantizer? | Replay corresponding blocks at three sizes. | Both curves predict the same ordering across formats and families. |
| 2 | When does a numerically better local edit invalidate a downstream correction? | Swap norm and direction on cached outputs. | Error norm explains the held-out loss differences. |
| 3 | Can a calibration sample transfer across decisions? | Score frozen candidate pairs on two sample designs. | The gain disappears on unseen pairs. |
| 4 | Can the lifetime of one error and the alignment of many predict drift? | Replay a recurrent layer on identical inputs. | Neither adds predictive value beyond a simple length curve. |
| 5 | When should precision change within decode? | Check the predicted traffic crossover with existing kernels. | No format switch pays for itself. |
| 6 | When does a small four-bit average loss warrant going lower? | Compare successful requests at the actual memory limit. | A four-bit alternative already meets the service and regression targets. |

The last question can be urgent for a particular deployment. It ranks lower for a general research program because the result is sensitive to device capacity and the request mix. The first two could change which conclusions researchers draw from almost every small-scale PTQ experiment.

[Research guide](../details/research.md) · [Previous · contribution standards](contributions.md) · [Six questions](../core/research.md)
