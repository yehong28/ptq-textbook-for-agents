# What would we try if the reviewers were right?

I started with the [earlier shortlist](new_ideas.md) and followed related questions into three other rejections, *The Butterfly Effect*, *Rescue Vector* and *The Misallocation of Precision*. These are selected exchanges from the [archived ICLR discussions](README.md#coverage-and-limits). Every submission here received a formal rejection. The measurements come from the authors. The proposed tests are brainstorming, with no claim of priority or replication.

## 1. Can we tell when the quantized model is right and its teacher is wrong?

A [Butterfly Effect reviewer](https://openreview.net/forum?id=5oSJKHhm1N&noteId=zHivd1xitF) noticed that on GSM8K every generation had diverged, while only 22.3% of final answers changed. They asked what happens when we actually run the code or check each instruction. The [reply](https://openreview.net/forum?id=5oSJKHhm1N&noteId=bLLQNlz0Yt) compares Qwen2.5-3B-Instruct with its GPTQ W4 version. I reconstructed counts from the reported percentages.

| Test | Both pass | Only full precision passes | Only W4 passes | Neither passes | Net change |
|---|---:|---:|---:|---:|---:|
| IFEval, 541 prompts | 255 | 64 | 59 | 163 | −5 |
| HumanEval, 164 problems | 89 | 34 | 7 | 34 | −27 |

On IFEval, copying the full-precision answer every time they disagree on success would throw away 59 wins to regain 64. On HumanEval the trade is much better. A difference in pass rates tells us little about how often we should trust the teacher on a specific prompt.

The same issue appears during repair. A [Rescue Vector reviewer](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=AIYcTSzd9R) asked for both directions of change. Steering a Qwen2.5-7B-Instruct FP4 model [fixed 322 answers and broke 211](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=cVcfwoKU24) across five tasks. These are changes relative to unsteered FP4. The [chair](https://openreview.net/forum?id=9RG3pdm8Zw&noteId=Ejl6rlDVRk) valued the breakdown but found the advantage over stronger quantizers uncertain.

**Where to look for a predictor.** A [Beyond Full Imitation reviewer](https://openreview.net/forum?id=L9KtDDbUfr&noteId=2ebsYbveim) asked whether random teacher intervention would work just as well. In a [small assisted-decoding test](https://openreview.net/forum?id=L9KtDDbUfr&noteId=4XFWYs4ZIR), replacing tokens when quantization weakened a learned preference yielded 64 correct samples versus 57 for random replacement and 63 for the teacher. Replacement rates were 4.76% and 4.41%. This was 30 HMMT problems sampled four times, so the one-sample edge over the teacher carries little weight.

**First test.** Take a shared prefix where the teacher and W4 disagree. Force each proposed token in turn, then let the same W4 model finish both branches. Compare correction benefit at similar teacher confidence, disagreement size and token position. Does knowing which way fine-tuning moved the probability help? Resample by problem. Check whether the apparent W4 wins recur across calibration draws and mild prompt changes. If confidence alone does as well, drop the extra base-model pass. If direction helps, use it offline to pick quantization scales and test one packed checkpoint.

## 2. Which layer caused the damage, and which one can repair it?

A [Misallocation of Precision reviewer](https://openreview.net/forum?id=FvwT42QPDE&noteId=2S9AKZJiYC) pointed out that a restored layer could compensate for other layers. The authors [repeated their probe](https://openreview.net/forum?id=FvwT42QPDE&noteId=iZ6a0PnEm8) on 24 sublayers under four different sets of prior repairs. Average rank correlation with the original ranking was 0.762, yet only three of the original top six survived in one setting. The [chair](https://openreview.net/forum?id=FvwT42QPDE&noteId=JOK5OfJIsw) also pointed out that averaging six individual effects leaves their joint effect unknown.

**Try both directions.** Quantize each sublayer alone in a clean model. Then restore it alone in the fully quantized model. For a layer with little damage in the first test and large recovery in the second, deliberately vary where the upstream errors originate. Can one small correction there repair several different upstream mistakes on held-out text? A positive result could let us concentrate extra precision in a few places. Check the final combination against equally many bytes spent on the largest isolated errors.

## 3. Which good configurations did the optimizer discard?

The [Contextual Utility reviewer](https://openreview.net/forum?id=W7ENwItdpD&noteId=CMlxWDDHA1) suspected that many proposed improvements claimed the same removable error. A [simple saturation curve](https://openreview.net/forum?id=W7ENwItdpD&noteId=ba2BlwsK09) explained much of the discrepancy. The [reviewer accepted that explanation](https://openreview.net/forum?id=W7ENwItdpD&noteId=DCgcYcwsFc) and kept their score because downstream gains failed to replicate consistently. The [last reply](https://openreview.net/forum?id=W7ENwItdpD&noteId=GgyUf3uT7N) reports that adding individual scores ruled out 28 of 29 proposals that actually met the loss constraint. Passing that constraint does not guarantee better task accuracy.

A [Config-Owen reviewer](https://openreview.net/forum?id=nVAjpjQ5y1&noteId=BVRj3YeIXs) questioned scoring experts against simplified neighbors. The [authors](https://openreview.net/forum?id=nVAjpjQ5y1&noteId=sQ8cG9zdOM) obtained a respectable 0.861 rank correlation over 40 configurations at 2.30 bits. That leaves open whether the last few swaps are in the right order.

**Test on a small MoE.** Freeze the chosen allocation. Replay the closest rejected equal-byte expert swaps in that actual model. Give random rejected swaps the same number of evaluations. Count profitable swaps and measure the combined held-out gain. If both groups are barren, improving the ranking is unlikely to pay.

## 4. Can two identical quantized models start training differently?

A [Beyond Shadow Weights reviewer](https://openreview.net/forum?id=VQXQTBmP5X&noteId=0PQLo7kBlz) noticed the methods started from different weights. On 4-bit Qwen2.5-0.5B, [starting conventional QAT from GPTQ](https://openreview.net/forum?id=VQXQTBmP5X&noteId=4c6Iyif39t) lowered C4 loss from 3.350 to 3.291, essentially tying [QAR at 3.297](https://openreview.net/forum?id=VQXQTBmP5X&noteId=C1aKbdUvZM). The effect shrank on larger models. A [separate reviewer request](https://openreview.net/forum?id=VQXQTBmP5X&noteId=eTQurpgPYz) elicited [large differences in how readily two-bit weights change codes](https://openreview.net/forum?id=VQXQTBmP5X&noteId=Hp8d1jSwkD).

**Hold the first forward pass identical.** Put each full-precision shadow weight at its rounding cell's center, near its original pretrained position clipped inside the cell, or at a shuffled position within the same code and scale group. Fix scales, optimizer state and batches. Does the distance to the next rounding boundary control which behaviors are easiest to learn? Check early code changes and final held-out loss. A transient difference alone would mainly matter for short training runs.

## 5. Where can a cheap read leak into future memory?

A [ReplaySSM reviewer](https://openreview.net/forum?id=8bCJW8E9CL&noteId=2KtARINgdN) asked what remained beyond periodic checkpointing. The [answer](https://openreview.net/forum?id=8bCJW8E9CL&noteId=vbWlswDdi3) distinguishes rounding less often from keeping rounded state out of future updates. One subtlety in [Appendix C.4](https://openreview.net/pdf?id=8bCJW8E9CL) is that a saved correction can itself contain error from a cheap read. The authors recompute it when refreshing the checkpoint. The [chair](https://openreview.net/forum?id=8bCJW8E9CL&noteId=wrGFwI6prM) questioned where the speed benefit survives.

**Test one perturbation.** Replay identical tokens. Corrupt one read at one layer, refresh its checkpoint, then measure which later layers still remember the corruption. Compare with a run that also fixes the inputs to downstream layers. If the local state recovers but later layers remain corrupted, cache precision could be allocated by how far a read error travels through the model.
