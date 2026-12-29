# Why the same calibration examples can select different models

**Which observations actually paid for the error?** Freeze two candidate reconstructions and score them on the same saved activations before refitting anything. If the ranking changes when you replay the two calibrators, inspect their token weights, targets and reductions. If the ranking agrees, move upstream to the examples that reached the hook or downstream to the fitting procedure.

Use [calibration data](../core/calibration.md) for the sampling question and [reconstruction](../core/reconstruction.md) for the effect of earlier layers on the target. The release-specific predictions here come from source inspection. Each link below leads to the corresponding implementation trace.

## A five-token control

Consider a one-output linear layer. One document has a single valid token with input column (1,0). The other has four valid tokens, each (0,1). Freeze two candidates whose reference-minus-decoded weight errors are A = (1.5,0) and B = (0,1). A makes a squared error of 2.25 once. B makes four squared errors of 1.

Normalize the token weights to sum to one. The weighted input Gram matrix H is diagonal here. Its entries are the total mass assigned to each document, and the two losses are `2.25 H₁₁` and `H₂₂`.

| Scoring rule | Diagonal of H | A | B | Preferred |
|---|---|---:|---:|---|
| Equal weight per valid token | (1/5, 4/5) | 0.45 | 0.80 | A |
| Equal weight per document | (1/2, 1/2) | 1.125 | 0.50 | B |
| Importance 4 on the first token and 1 elsewhere | (4/8, 4/8) | 1.125 | 0.50 | B |
| Same importance values, with the 4 moved to the last token | (1/8, 7/8) | 0.28125 | 0.875 | A |

Two consequences matter in practice. First, an importance-weighted fit can agree exactly with document averaging on one dataset. Change the length of the second document and score again to distinguish the rules. Second, moving a single importance entry preserves the shape, sum and histogram of the weights while reversing the decision.

[GuidedQuant](traces/GuidedQuant.md) contracts per-token output-gradient statistics with the replayed activations for each output group. Check a group **before damping**. The unnormalized weighted Gram in the third row should have diagonal (4,4), and in the fourth row (1,7). Restore the original ordering by moving scores and activations together. If the matrix changes under that paired move beyond rounding error, compare token offsets and masks. Also inspect the matrix produced with `--is_nosal` on a fresh run. The flag changes output paths while the accumulation call still receives a saliency directory. A different filename alone leaves the intervention uncertain.

## Localize the first disagreement

Keep ordered example IDs, valid lengths, token or image preprocessing, capture counts, positions, masks, checkpoint and tokenizer revision with each derived file. For a reduced investigation, keep one block's actual inputs too. A run can reuse correct statistics for a previous experiment while silently ignoring the new seed.

| Symptom | Observation to capture | Decisive control |
|---|---|---|
| The last windows look unusually easy | [RPTQ4LLM](traces/RPTQ4LLM.md) allocates 128 rows. Its three-way mixture yields 126 windows on a fresh default load. | Compare the catcher count with replay length. Replay the 126 real rows alone, then add the two zero rows explicitly. Check the next block too, since biases can turn zeros into a signal. |
| Reversing the same examples changes a static range | [PrefixQuant](traces/PrefixQuant.md) excludes prefix positions and updates a moving average of per-call maxima. | Freeze the chosen prefix IDs and the rotated states. Maxima 1 then 100 give 1.99, while 100 then 1 give 99.01. Re-selecting the prefix during this test introduces another change. |
| A rare spike disappears before the search starts | [DuQuant](traces/DuQuant.md) initializes rotation search with a position-wise mean across samples. | Put +4 and −4 at the same position and feature in two samples. The search input there is zero. Retain the original samples and score the selected rotation on both. Measure absolute peak and range separately. |
| The fold preserves dense outputs but exported logits drift | [SmoothQuant](traces/smoothquant.md) estimates per-channel maxima before smoothing and scalar inference ranges afterward. | Check a shared norm and every consumer with rounding disabled. Regenerate the second pass from that exact folded checkpoint, then isolate probability rounding in OPT attention. |

The same perturbation has different predictions in these programs. Permuting already captured rows leaves a global maximum unchanged and preserves a sample mean up to arithmetic error. An exponential moving average can change. Repartitioning the text **before** model execution also changes causal context, so that experiment cannot isolate the reduction.

## Resolve disagreements about the teacher

Distinguish the already compressed upstream network from an explicit token prefix. For a floating block F, let X and Z be its inputs from floating and compressed upstream layers on the same examples. Retain `F(X)`, `F(Z)` and the candidate output `Q(Z)`. Hold any explicit token prefix fixed in all three calls.

- [BRECQ](traces/BRECQ.md) fits weights against the floating path with the compressed upstream input. The activation pass defaults to a matched floating input in the single-GPU script. For a residual block compare after addition and ReLU. Check the chosen loss mode before attributing changes to Fisher weighting.
- [OmniQuant](traces/OmniQuant.md) normally compares `Q(Z)` with `F(X)`. Its extra-target option adds the squared error against `F(Z)`. PrefixQuant's optional two-target training averages the two losses. For scalar targets 10 and 6 both objectives prefer 8, yet their minimum values are 8 and 4. The factor also changes the gradient magnitude.

If the local error against `F(Z)` improves while error against `F(X)` rises, inspect the signed residuals. An earlier error may have been canceled by the old block. Decide between candidates using held-out end-to-end quality with the same inputs and scoring positions.

## Separate learning from conversion

[SpinQuant](traces/SpinQuant.md) gives a useful final control. A rotation trained at W16A4KV4 can be evaluated at W4A4KV4 after GPTQ. A W4 training run introduces round-to-nearest weight error during learning. Save the same initial rotation and both learned versions. Convert all three with identical GPTQ examples, order and settings. Refit grids in each resulting basis. Compare dense equivalence first and paired held-out token losses after conversion.

These controls diagnose a change in the calibration experiment. They cannot establish deployment speed or the advantage of a method across datasets. Once an isolated control passes, repeat on independent calibration draws with a shared untouched evaluation set. Report variation across draws separately from variation across evaluation examples.
