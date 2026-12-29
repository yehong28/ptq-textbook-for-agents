# Merging updates into low-bit weights

## Core

- [QA-LoRA (2023)](https://arxiv.org/abs/2309.14717) — Changes the degrees of freedom of the adapter and group quantizer together so the trained correction can be incorporated into the quantized representation. A conventional unconstrained low-rank update need not admit such a merge. · [Repository walkthrough](../../repository-walkthroughs/core/2309.14717.md)

- [L4Q (2024)](https://arxiv.org/abs/2402.04902) — Combines LoRA and quantization-aware fine-tuning within the same training objective. The optimizer can respond to the error that applying the quantizer to the updated weights creates. · [Independent implementation](../../repository-walkthroughs/core/2402.04902.md)

- [LR-QAT (2024)](https://arxiv.org/abs/2406.06385) — Places a low-rank auxiliary update relative to the quantization grid. This turns the rank of a continuous update into a constraint on the discrete matrix that training can produce. · [Repository walkthrough](../../repository-walkthroughs/core/2406.06385.md)

## Methods

### Which quantity absorbs the update?

- [PEQA (2023)](https://arxiv.org/abs/2305.14152) — Learns scales with fixed quantized values. Every weight in a group can change proportionally, and the resulting representation retains the original form.

- [LoTA-QAF (2025)](https://arxiv.org/abs/2505.18724) — Constrains the update to a ternary representation aligned with the weight grid. Its mergeability argument motivates checking exact representability of both interior and endpoint changes.

- [Scale-QLoRA (2026)](https://arxiv.org/abs/2609.04526) — Constrains updated scales to the allowed scale alphabet during training. A mathematically valid change to a real-valued scale can disappear entirely once the stored scale is rounded.

- [SALTQ (2026)](https://arxiv.org/abs/2612.24385) — Updates selected high-saliency columns within the target bit width and uses shared zero-point updates elsewhere. It offers a different compromise between independent code movement and group-wide changes.

### When does quantization enter the update?

- [QLoRA (2023)](https://arxiv.org/abs/2305.14314) — Provides the separate-branch reference. The output of a frozen quantized matrix plus a wider correction defines the function that a later merge is trying to match.

- [LoftQ (2023)](https://arxiv.org/abs/2310.08659) — Jointly initializes the quantized matrix and low-rank correction. It lets us ask whether a decomposition that produces a good starting function also leaves room for a later merge.

- [FALQON (2025)](https://arxiv.org/abs/2510.24061) — Merges low-rank updates into a low-precision backbone during fine-tuning and uses a row-wise proxy update. It provides a contrast with ordinary separate-branch training and a single final projection.

- [Bit-by-Bit (2026)](https://arxiv.org/abs/2604.07888) — Uses nested precision grids in progressive training. Its representation gives a comparison for experiments where one merged update must remain useful at several widths.

### Which information is available when the update is merged?

- [QuAILoRA (2024)](https://arxiv.org/abs/2410.14713) — Incorporates knowledge of the original quantization error into the initial correction. An update carrying that repair may behave differently when merged into the original matrix and when merged into the decoded quantized base.

- [QATFactory (2026)](https://arxiv.org/abs/2609.39223) — Evaluates exported checkpoints after full-parameter and LoRA training across different numerical formats. It supplies a check on results reported only for a training-time simulation.

<!-- CONFERENCE CHAPTERS -->
## Conference papers

[Read this chapter in the paper edition](../../../output/main-conference.html#t8)

[Delta-CoMe](../../../output/main-conference.html#paper-Q361) · [LoTA-QAF](../../../output/main-conference.html#paper-Q437) · [PRINMIX](../../../output/main-conference.html#paper-Q238)

### Manuscript studies

#### II.8.1 · Delta-CoMe: Training-Free Delta-Compression with Mixed-Precision for Large Language Models

**NeurIPS 2024 · #361** · Bowen Ping, Shuo Wang, Hanqing Wang, Xu Han, Yuzhuang Xu, Yukun Yan, Yun Chen, Baobao Chang, Zhiyuan Liu, Maosong Sun

[Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/37664246a1e07e212ddacea6e5a523f2-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2024/hash/37664246a1e07e212ddacea6e5a523f2-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/37664246a1e07e212ddacea6e5a523f2-Paper-Conference.pdf#page=1) · [pp. 5–7](https://proceedings.neurips.cc/paper_files/paper/2024/file/37664246a1e07e212ddacea6e5a523f2-Paper-Conference.pdf#page=5)

Delta-CoMe stores the original language model once. For each task it subtracts the base weights from the fine-tuned weights and decomposes each matrix of differences into singular vectors and singular values. The vectors associated with larger singular values receive more bits. The comparison method, BitDelta, stores the sign of each weight change with a shared magnitude.

For a selected range of singular values, the authors first round the corresponding vectors on the input side of the layer using example inputs. They pass those examples through the rounded vectors and multiply by the singular values. The resulting activations become the calibration inputs for the vectors on the output side. The compression settings specify the rank interval and number of bits for each group. Both sets of vectors contribute to the budget.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/37664246a1e07e212ddacea6e5a523f2-Paper-Conference.pdf#page=1) · [pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2024/file/37664246a1e07e212ddacea6e5a523f2-Paper-Conference.pdf#page=6)

The compression ratio refers to the task-specific changes. The authors reconstruct each specialist and test it on the task it was trained for, including chat safety, mathematical reasoning and code generation.

The 7B comparisons use different starting checkpoints for different tasks. WizardMath is paired with Llama 2, Magicoder with the Python version of Code Llama, and the chat model with Llama 2. The authors measure each reconstructed model against the corresponding uncompressed specialist. The storage ratio uses the size of a full-precision update as its denominator.

##### Reported results  ·  [p. 7](https://proceedings.neurips.cc/paper_files/paper/2024/file/37664246a1e07e212ddacea6e5a523f2-Paper-Conference.pdf#page=7)

At the reported 1/16 ratio BitDelta nearly retains Llama-2-Chat 7B SafetyBench (59.5 to 59.3) yet WizardMath GSM8K drops from 55.2 to 45.6 and Magicoder HumanEval from 70.7 to 57.3. Delta-CoMe reaches 53.6 and 67.1 respectively.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2024/file/37664246a1e07e212ddacea6e5a523f2-Paper-Conference.pdf#page=1)

> “existing low-rank and low-bit compression methods can significantly harm the model performance”

##### Our interpretation of the idea

A score close to the original on chat safety might tempt us to use a single sign for every specialist's update. We would hesitate because math and code accuracy are central to what those other customers bought. Those comparisons change both checkpoint and benchmark. They cannot establish that code updates are inherently harder to compress.

#### II.8.2 · LoTA-QAF: Lossless Ternary Adaptation for Quantization-Aware Fine-Tuning

**NeurIPS 2025 · #437** · Junyu Chen, Junzhuo Li, Zhen Peng, Wenjie Wang, Yuxiang Ren, Long Shi, Xuming Hu

[Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/9a16935bf54c4af233e25d998b7f4a2c-Paper-Conference.pdf) · [Proceedings](https://proceedings.neurips.cc/paper_files/paper/2025/hash/9a16935bf54c4af233e25d998b7f4a2c-Abstract-Conference.html)

##### What the paper does  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/9a16935bf54c4af233e25d998b7f4a2c-Paper-Conference.pdf#page=1) · [pp. 3–5](https://proceedings.neurips.cc/paper_files/paper/2025/file/9a16935bf54c4af233e25d998b7f4a2c-Paper-Conference.pdf#page=3) · [p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/9a16935bf54c4af233e25d998b7f4a2c-Paper-Conference.pdf#page=7)

LoTA-QAF fine-tunes a quantized language model with an adapter that can move a weight up by one grid step, move it down by one step or leave it unchanged. Those three choices let the authors merge the adapter into the existing weight representation after training.

The adapter maintains an auxiliary matrix whose entries can vary over a wider range than the three possible changes. During a forward pass, values with magnitude below a threshold produce zero. A value beyond the threshold produces the sign of that entry. The resulting integer adjustment uses the weight’s existing quantization step. This allows the update to be represented using the same scale and integer grid as the stored checkpoint.

##### How the authors studied it  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/9a16935bf54c4af233e25d998b7f4a2c-Paper-Conference.pdf#page=1) · [p. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/9a16935bf54c4af233e25d998b7f4a2c-Paper-Conference.pdf#page=3) · [pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2025/file/9a16935bf54c4af233e25d998b7f4a2c-Paper-Conference.pdf#page=6)

The comparison uses a GPTQ checkpoint with a separate 16-bit LoRA update. On the 70B model the authors report five-shot scores on MMLU and evaluate individual tasks with no examples in the prompt, including arithmetic reasoning and SQL generation.

The 70B table gives four subject groups for MMLU and an average. It lists three separately trained applications, mathematical word problems, SQL and data-to-text generation on ViGGO. The GPTQ row without an adapter gives 81.81 on MMLU. The comparison below uses the adapted versions and retains each task-specific column.

##### Reported results  ·  [p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/9a16935bf54c4af233e25d998b7f4a2c-Paper-Conference.pdf#page=7)

On four-bit Llama 70B, LoTA-QAF and GPTQ plus 16-bit LoRA give five-shot MMLU averages of 81.84 and 81.83. Their task-specific zero-shot scores are 87.04 and 90.14 on GSM8K, 78.50 and 82.90 on SQL, and 86.46 and 89.72 on ViGGO.

##### From the paper  ·  [p. 1](https://proceedings.neurips.cc/paper_files/paper/2025/file/9a16935bf54c4af233e25d998b7f4a2c-Paper-Conference.pdf#page=1)

> “For task-specific fine-tuning, 16-bit LoRA achieves superior results, but LoTA-QAF still outperforms other methods.”

##### Our interpretation of the idea

The attractive promise is an exact merge with no separate adapter to execute. We distinguish that form of losslessness from matching a more flexible update on the intended task. For a text-to-SQL service we would give SQL accuracy priority over MMLU. A system with a hard ban on extra adapter memory could still favor the ternary route despite that cost.

#### II.8.3 · Principled SVD-based Delta Compression via Quantization Error Minimization

**ICML 2026 · #238** · Boya Xiong, Shuo Wang, Weifeng Ge, Guanhua Chen, Yun Chen

[Paper](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf) · [Proceedings](https://proceedings.mlr.press/v306/xiong26k.html) · [OpenReview](https://openreview.net/forum?id=ErqvESaJpk)

##### What the paper does  ·  [pp. 1–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf#page=1)

Several specialist models can share the same underlying checkpoint. PRINMIX stores each specialist as an update to that checkpoint. A singular value decomposition writes the update as a sum of matrices, each formed from a pair of vectors and a scalar that determines its contribution. The method estimates rounding error at several precisions for each component and solves an integer allocation problem under a storage budget.

For each component the authors build a list of estimated reconstruction costs, one for each candidate width. The decision variables select exactly one entry from every list. One constraint limits total bits and another limits how many distinct widths can be active. The selected assignments minimize the sum of the estimated costs. The quantization step uses a reconstruction procedure based on GPTQ.

##### How the authors studied it  ·  [pp. 1–3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf#page=1) · [pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf#page=5) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf#page=8)

The authors compare reconstructed specialists with the original checkpoints and simpler compressed updates on reasoning, coding and vision tasks.

PRINMIX uses 128 random C4 sequences of 2,048 tokens for calibration. Table 1 identifies a different base for the two reasoning models. The 7B R1 distillate is paired with Qwen2.5-Math and the 14B version with Qwen2.5. The one-sixteenth budget applies to the difference from each model’s own base.

##### Reported results  ·  [p. 1](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf#page=1) · [pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf#page=5) · [pp. 8–9](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf#page=8)

At 1/16 storage for the weight update, BitDelta leaves Qwen2.5-Coder-Instruct 7B at 83.5 on HumanEval versus 87.2 aligned, yet sends DeepSeek-R1-Distill-Qwen 7B Math500 from 86.0 to 1.4, well below the base model’s 70.6. PRINMIX gets 82.7. The same BitDelta budget on Math500 preserves 71.2 of 80.2 for Qwen2.5-Math-Instruct 7B and 82.8 of 87.4 for the 14B R1 distillate (Tables 2–3).

##### From the paper  ·  [p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf#page=3)

> “BitDelta, which compresses delta weight into 1-bit, using a trainable high-precision scaling factor for each delta weight matrix.”

##### Our interpretation of the idea

An update can be small in norm yet carry nearly all the information that distinguishes a specialist from its base. A sign-only approximation keeps the direction of each individual change while discarding differences in magnitude within a matrix. Scoring the reconstructed model against its own base makes a useful distinction between losing the benefit of adaptation and actively disrupting skills it already had.

<!-- END CONFERENCE CHAPTERS -->

## Negative results

### Merging more often can erase late updates

Repeatedly fold a low-rank update into an NF4 base to reuse the adapter capacity. In [LoQT, NeurIPS 2024, Figure 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/d0c6bc641a56bebee9d985b937307367-Paper-Conference.pdf#page=8), the 130M C4 run stagnates early with ordinary repeated quantization. Carrying merge error forward improves perplexity by about 3.5 points. Increasing the interval between merges adds about another 1.5. As learning rates decay, a fixed interval can accumulate too little change to cross rounding boundaries.

**Test.** Plot the fraction of intended update energy retained by each merge. Match the total number of merges when comparing schedules, so that timing and cumulative rounding count can be separated.

## Future work

### Which task updates can a given decoder absorb exactly?

For a fixed group of codes, changes in scale and offset can produce only a restricted family of decoded updates. Derive a feasibility test that includes the permitted offset type, representable scales and the option to change a limited number of codes. Apply it to real QA-LoRA updates. Distinguish failure of the representation from failure of a particular merge algorithm by enumerating small groups.

### Can a merge preserve the action of an update without preserving its entries?

An adapter is trained for the outputs it produces on inputs, while many export procedures approximate the matrix entrywise. Search legal low-bit groups to match the separate branch on a calibration set. Compare with direct nearest rounding and an exact small-group solution. Evaluate on shifted inputs and rare tokens. Loss concentrated in unseen input directions would reveal precisely where a data-dependent merge is fragile.

### Does a low-rank update survive repeated task additions?

Merge several adapters one at a time and compare with a single projection of their summed updates. Permute the order without changing the individual adapters. Quantify the spread across permutations and isolate the contribution from refitting scales after every merge. A large order effect even at fixed scales suggests that discarded sub-step updates should be accumulated separately before any irreversible code change.

### How much rank is consumed by lack of headroom?

A weight on an extreme code cannot move farther outward at a fixed scale. Compare ordinary quantization with an initialization deliberately reserving one extreme level in groups predicted to receive outward updates. Match the original task loss as closely as possible. Measure whether unused levels prevent clipping during later adaptation, and whether lost initial resolution costs more than the added freedom is worth.

### Which notion of a lossless merge survives a second adaptation?

LoTA-QAF studies the relationship between one learned update and the available grid. Compose two independently mergeable updates on the same groups. Determine when their sum is still admissible and when an endpoint or a scale change breaks the guarantee. Compare independent training with joint training under an explicit composition constraint. A useful result would identify a sufficient condition that can be checked from the two updates alone.

### Can useful gradients be recovered for a scale that almost never moves?

Scale-QLoRA exposes the quantization of the scale plane. Estimate the loss difference between the neighboring legal scales on both sides of each trainable scale. Compare ordinary surrogate gradients with a rule that predicts the better discrete neighbor. Record groups where neither neighbor helps alone but paired changes do. This would distinguish a poor local estimator from a genuinely coupled optimization problem.

### Is the original matrix always the right merge target?

Train an adapter on decoded weights and export it against the original checkpoint, the decoded checkpoint and a fitted interpolation. Evaluate the projection of the adapter onto the original residual to predict when merging into the original matrix counts a repair twice. Hold the final quantizer fixed. Test whether that predictor still works for a task far from the corpus used to fit the base.

### Can a learned update preserve several nested widths?

Using the nested grids in Bit-by-Bit, train one correction at the highest precision and evaluate its coarser projections. Compare with alternating-width training and with separate corrections whose total storage matches the shared solution. Measure which task decisions change first as low bits disappear. A correction concentrated in the discarded bits may be excellent at the top width and effectively absent everywhere else.

### When does changing a zero point affect unrelated features?

SALTQ can move a group through a shared offset. Find groups where a few channels dominate the task gradient and the rest are important to unrelated capabilities. Compare zero-point changes, multiplicative scale changes and selected code edits under equal numbers of trainable scalars. Test whether regrouping by gradient sign reduces unintended output movement more than regrouping by similar weight magnitude.

### What is the smallest certificate of a successful merge?

Evaluate the separate adapter and the merged model on a large development pool. Build a small probe set selected to excite directions that the legal projection changed most. Compare it with ordinary task prompts at the same size. On unseen adapters, estimate the probability of falsely accepting a merge with a material task regression. A probe set selected after seeing the failing merges would give an optimistic answer.
