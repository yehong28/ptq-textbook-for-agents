# PTQ research decisions

**The most informative next run is a fixed-activation replay followed by a matched fresh-forward test.** The two stages distinguish an effect of how much weight each document receives from an effect of changing the context actually seen by the model. This question connects calibration research, task transfer and quantization implementation with a relatively small first experiment.

[Paper library](../../paper-index.html) · [Ranked proposals](../research_opportunities/README.md) · [Textbook](../textbook/README.md) · [Experiment design lab](../textbook/ch18-calibration-experiments.md)

## 1. Decide which claim the next run must support

| Claim | What is established so far | What would change the interpretation |
|---|---|---|
| FragCal helps SR-V2 at two bits on the main panel | The [six reported models](../research_opportunities/fragcal/README.md) all improve. Their mean gain over Pile-200 is 1.83 percentage points. Five models informed the exploratory selection of task families. | Measure additional model families and report the strict task group separately after item-level exclusions. |
| Iterative optimizers benefit more as a class | At three bits the [matched four-method contrast](../research_opportunities/fragcal/matched_w3.csv) averages +0.059 points, with three positive models out of six. | Keep baseline accuracy, code ranges, references, processed tokens and implementation fixed while varying the update rule. The current panel cannot identify that intervention. |
| Gains transfer beyond the source distribution | On [one 70B checkpoint](../research_opportunities/fragcal/task_panels.md), the selected three contribute 0.69 points of SR-V2’s reconstructed 0.855-point gain. The strict five contribute 0.0725 points. | Compare disjoint content in the same format, the same content in a new format, and a separate held-out task family. |
| Equal document weighting improves calibration | In the [fixed-vector controls](../research_opportunities/pilot/controls.md), domain A benefits when it occupies short windows and loses when it occupies long ones. | If the effect persists after matching topic shares and holding vectors fixed, check the variance and within-topic distribution induced by the weights. |
| Faster decoding cuts the cost of useful work | In the [reasoning scenarios](../research_opportunities/reasoning/explorer.html), 11 of 96 task comparisons finish sooner yet spend more time per correct answer at an assumed 1.5× rate with zero overhead. | Benchmark a real workload with accepted-answer counts, timeouts, observed throughput and energy on the same trace. |

## 2. Run the cheapest discriminating tests first

**Before a forward pass.** Use the [overlap audit](../research_opportunities/overlap/README.md) on the actual calibration pools and evaluation items. Keep a manual decision for each match. Identical question stems can have different options. A completion match can be shared boilerplate. Store one exclusion mask per seed and task and apply it to both policies.

**After one activation capture per stream.** Choose three layers and three calibration streams. Hold 65,536 nonpadding positions per topic fixed. The [replay tool](../research_opportunities/pilot/cached_fits.md) compares three length assignments and three weighting rules for 81 layer fits. Verify the token-weighted code digest is unchanged within each layer and stream. A difference in that control invalidates attribution to the alternative weights.

**Before choosing a checkpoint.** Score normalized loss by topic and compute the evaluation mixture from specified deployment shares. In the synthetic B-short example the equal-window policy wins on mean raw loss below roughly 31% A, but loses at a 50/50 mixture. The [chapter calculation](check_calibration_chapter.py) distinguishes averaging losses from averaging percentage changes.

**Spend the next model run on a disagreement.** If two policies rank differently on equal-topic and deployment loss, carry both to a held-out evaluation with fresh contexts. Save the attention backend, token counts, scale values and serialized model sizes. Compare actual quality on the same prompts. The synthetic result establishes a mechanism under controlled assumptions. The real-model result is still open.

## 3. Check these records before quoting them

- [FragCal Table 50](../research_opportunities/fragcal/task_panels.md) has a small inconsistency. The ten GPTQ W3 changes average +0.108 percentage points. The printed average is +0.12. The ordinary rounding intervals miss by at least 0.002. Regenerate both from the same score file.
- [AdpQ and statistical pre-calibration](fast_calibration/Statistical-pre-calibration.md) share authors, four perplexity cells and three conversion times. Keep both IDs for discovery and count the overlapping results once in evidence summaries.
- [Four Over Six](fast_systems/Four-Over-Six.md) has three averages outside a simple equal-weight rounding check. Verify the weighting convention before using the reported margins.
- [DLLMQuant](reviews/DLLMQuant.md) illustrates the difference between dividing displayed rates and averaging reported speedup factors. Keep the model, device and reference configuration beside any ratio.
- [2PTC](fast_methods/2PTC.md) motivates a replay check for codebook changes after compensation. The [worked example](../textbook/ch13-14-codebook-fitting-and-storage.md) reduces a frozen objective from 0.1813 to 0.1701 and increases the actual replay loss to 0.1933.

## 4. Keep the sources of uncertainty separate

The 200 identifiers include related papers and training comparators. The 104 additions have selected primary-text readings, with coverage recorded in the [index](../literature_index.csv). Review assessments use archived summaries because live forum access failed. Model response estimates come from published rounded scores. Numerical fixtures use synthetic CPU inputs. The project has no new model-level accuracy or GPU timing result.
