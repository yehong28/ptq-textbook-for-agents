# Reading a quantization implementation

[Core papers and algorithms](../ptq/repository-walkthroughs/core/README.md) · [Conference walkthroughs](../ptq/repository-walkthroughs/README.md)

Start with the first quantity that disagrees. Pick the corresponding chapter, then open the method's source trace. Each trace follows a specific revision through the functions that control the result. A link to a source line opens that exact commit.

| Observation | First comparison | Worked example |
|---|---|---|
| A different solver wins on the same weights | [Rounding order and the fitted grid](rounding.md) | Two free-coordinate solves reverse their ranking on new inputs. |
| Rerunning calibration changes the winner | [Which tokens and targets count](calibration.md) | Moving one importance score reverses the choice while preserving the score histogram. |
| The bit budget balances but the model is too large | [What the extra bit buys](allocation.md) | A 16-bit index and a pair of 8-bit indices cost 2.504 and 2.008 bits per weight after tables and scales. |
| Generation first diverges after a long prompt | [When compressed history is read](cache.md) | At token 256 two paths store 256 compressed keys, but only one uses them all for that query. |
| An outlier disappears but dense outputs change | [Where the large value went](bases.md) | One perturbation separates a lossy channel merge from three exact changes of coordinates. |
| Two four-bit models disagree | [What a low-bit product needs](formats.md) | Moving one peak across a group boundary changes which scales and codes must be recomputed. |
| A cache fits in theory but gives different scores | [Stored layouts and actual reads](cache-formats.md) | Identical attention rows can select different keys under two plausible denominators. |
| A calibration or evaluation result changes with the tokenizer | [Which tokens count](selection.md) | Pooling, grid fitting and the answer mask each give tokens different weights. |

**A saved experiment.** [When eight individually good edits interact](edits.md) compares stale and refreshed scores on GPT-2, using the same edit count as a control. The improvement on a local projection and the change in held-out token loss can point in opposite directions.

## Find the released path

The [searchable paper index](../paper-index.html) also includes a broader conference collection. In **More filters**, select **Method walkthrough** for extended comparisons or **Repository reading** for shorter source notes. These overlap with the focused traces below.

From the textbook root, use `python -B lookup.py --code SliM-LLM` for a method, `python -B lookup.py --code QServe` for both sides of a format, or `python -B lookup.py --code "dead columns"` for matching passages. A normal paper lookup also lists its source traces. The [machine-readable index](index.tsv) gives the paper version, repository, exact revision, check and first question for each trace.

| What to inspect | Source traces |
|---|---|
| Scalar grids, feedback and exceptions | [GPTQ](traces/gptq.md) · [AWQ](traces/llm-awq.md) · [OBC](traces/OBC.md) · [MagR](traces/MagR.md) · [OWQ](traces/owq.md) · [SpQR](traces/SpQR.md) |
| Calibration, block loss and inherited error | [BRECQ](traces/BRECQ.md) · [OmniQuant](traces/OmniQuant.md) · [GuidedQuant](traces/GuidedQuant.md) · [QEP](traces/qep.md) |
| Activation ranges and prefixes | [SmoothQuant](traces/smoothquant.md) · [RPTQ](traces/RPTQ4LLM.md) · [PrefixQuant](traces/PrefixQuant.md) · [IntactKV](traces/IntactKV.md) |
| Equivalent transforms and placement | [QuIP](traces/QuIP.md) · [QuaRot](traces/QuaRot.md) · [SpinQuant](traces/SpinQuant.md) · [DuQuant](traces/DuQuant.md) · [FlatQuant](traces/FlatQuant.md) |
| Codebooks, masks and budgets | [SqueezeLLM](traces/SqueezeLLM.md) · [AQLM](traces/AQLM.md) · [VPTQ](traces/VPTQ.md) · [BiLLM](traces/BiLLM.md) · [SliM-LLM](traces/SliM-LLM.md) · [MC-MoE](traces/MC-MoE.md) |
| Attention and stored history | [KIVI](traces/KIVI.md) · [KVQuant](traces/KVQuant.md) · [KVTuner](traces/KVTuner.md) · [QJL](traces/QJL.md) · [GEAR](traces/GEAR.md) |
| Checkpoint conversion and serving | [DeepCompressor](traces/deepcompressor.md) · [OmniServe](traces/omniserve.md) |
| Activation transformations | [Outlier Suppression+](traces/Outlier_Suppression_Plus.md) · [SmoothRot](traces/smoothrot.md) · [QLLM](traces/QLLM.md) · [ResQ](traces/project-resq.md) |
| Low-bit products | [QUIK](traces/QUIK.md) · [LLM-FP4](traces/LLM-FP4.md) · [FP-Quant](traces/FP-Quant.md) · [Q-Palette](traces/Q-Palette.md) |
| Cache representations | [SKVQ](traces/SKVQ.md) · [ZipCache](traces/ZipCache.md) · [PolarQuant](traces/PolarQuant.md) · [CommVQ](traces/CommVQ.md) |
| Selection and scoring | [COLA](traces/COLA.md) · [ZipCal](traces/ZipCal.md) · [Evaluating Quantized LLMs](traces/qllm-eval.md) · [Quantization strategy evaluation](traces/quant_eval.md) |

## Record the earliest disagreement

1. Pin the model, tokenizer, commit, entry script and arguments after defaults. Keep actual token IDs, positions and calibration order. Save a hash of each cached statistic or plan.
2. Capture the same layer twice on fixed inputs. First leave rounding off and test the purported dense equivalence. Then check the continuous correction, code selection and independently decoded output in that order.
3. Save and reload one projection. Compare shapes, signedness, scales, zero points, permutations and exact integer fields before testing the fused kernel. Include a group boundary, a partially filled group if supported and the row count that triggers another kernel.
4. Measure the consequences on held-out tokens. Report teacher-forced error separately from changes under free generation. Record actual resident bytes, temporary allocations, latency and throughput separately.

When recording a discrepancy, give the earliest failing quantity, its expected and observed values, the exact revision and line, and one control that would disprove your explanation. A failure predicted by source inspection still needs an executed reproducer before it can be called an observed failure.

## Evidence limits

The 48 repositories cover 47 papers. DeepCompressor and OmniServe cover different parts of QServe. These are targeted program readings. The arithmetic in [the four comparisons](comparisons.py) and the twelve method check scripts runs without importing the repositories. Run `python -B implementations/comparisons.py` or use `python -B verify.py --numerics` with NumPy for the whole textbook. The optional [MC-MoE plan check](checks/allocation.py) needs the nine original plan files. It inspects integer opcodes without executing the serialized objects. The [selection checks](checks/selection.py) can also compare twelve ZipCal tables and four preprocessing functions in their respective local checkouts.

No model, downloaded repository code or GPU workload was run for this edition. Timings and task results belong to the stated sources. QuIP uses existing paper notes. The KVTuner evaluation submodule was absent. The [SpQR review discussion](traces/SpQR.md#reviewer-evidence) and [OmniQuant review discussion](traces/sources/8Wuvhh0LYW.md) cover official reviews and related notes alongside manuscript excerpts. Neither changes the [full-manuscript ledger](../reviews/readings/coverage.md).

[Return to the textbook](../AGENTS.md)
