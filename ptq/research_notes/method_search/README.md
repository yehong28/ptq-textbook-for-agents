# Which LLM quantizer would I build?

26 December 2026 · Read the full report (workspace file `ptq/research_notes/method_search/reader.html`) · [47 comparisons](evidence.csv) · [239 task scores](task_scores.csv) · [Paper register](references.csv)

**I would start with weight-only 2-bit quantization on Llama-3.1-8B-Instruct and aim to beat the strongest reproducible scalar result on 70B-Instruct.** Freeze the format. For each promising hidden channel try a few legal gate and up weight rows. For each pair solve for its best legal down column, then select the entire triple by how well it restores the block's output. The [method note](channel.md) gives the actual update, two examples and the controls. It requires no extra inference tensor. A lot of proposals end up spending bits, changing the calibration budget or changing the scorer. This one can win or lose with all three fixed.

**No new LLM scores are claimed.** These are research recommendations and recalculations from published tables. I did not access the Intel cluster, download weights, start a model sweep or establish that any idea is novel. I chose a benchmark and a group-128 weight-only format to make the recommendation concrete. The old Intel cards' exact model, usable tile memory and measured speed remain unspecified.

## The result to beat

[ReCast Tables 1 and 2](https://arxiv.org/pdf/2612.19368#page=7) are a tougher starting point than plain GPTQ for this question. The five zero-shot tasks are ARC-C, ARC-E, HellaSwag, PIQA and WinoGrande. Reproduce each baseline with its actual task definitions, normalized scoring where applicable, tensors and bit budget. Use the same packed reload for the intervention and its matched control.

| Llama-3.1-70B-Instruct | Reported five-task mean | Interpretation |
|---|---:|---|
| SignRoundV2, 2.125 bpw | 75.45 | Before global refinement |
| ReCast + GPTQ, 2.125 | **75.60** | First target, before end-to-end refinement |
| SignRoundV2 after scale refinement, 2.125 | 76.72 | Strong simple control |
| ReCast + GPTQ after scale refinement, 2.125 | **77.14** | Main published scalar reference for this setting |
| QTIP, nominal 2.00 | 77.25 | Different representation, from [GSQ Table 1](https://arxiv.org/pdf/2604.18556#page=8) |
| FP16 | 78.99 | Context for the small remaining gap |

**Start with the 75.60 comparison.** [ReCast's settings](https://arxiv.org/pdf/2612.19368#page=14) use a signed scale whose sign encodes the grid orientation, prefix width two, 1,000 Adam steps per block, and one GPTQ pass with damping 0.01. Its optional model-wide scale refinement uses 16.8 million FineWeb-Edu tokens and teacher KL. That makes 77.14 a second, more expensive target. Run that check only for a method already winning without it. Let both sides use the same additional refinement.

A useful target would be **+0.5 percentage points over the best locally reproduced matched scalar baseline** with a positive paired interval and a second model family showing the same direction. That would mean 76.10 before refinement and 77.64 afterwards if the reported references reproduce. These are proposed thresholds. A strong 2.25-bpw asymmetric run belongs on a separate curve. For an unrestricted compression claim compare modern trellis and vector formats by total stored bytes.

## The big-model alternative is unusually concrete

The authors of [BitsMoE](https://github.com/ntuliuteam/BitsMoE) released quantized 30B, 80B and 235B checkpoints. I traced the down-projection kernel to the FP16 singular magnitudes that can be edited without changing its layout. Three candidate updates follow naturally. Refit existing magnitudes jointly, fit several plausible routed combinations on the same input, or re-encode the common 8-bit basis against the deployed mixture residual. **Joint fitting alone overlaps BitMoE** [Eq. 4](https://openreview.net/forum?id=eTic76nLQW). The [route note](route.md) shows which intervention might go further and how to drop it if an ordinary solve works equally well.

* The released weights occupy **11.233 GB, 27.000 GB and 66.533 GB** respectively, decimal weight shards only. The original 80B index includes 1,553 multi-token prediction tensors absent in the transformed index. See [exact counts, sources and revision IDs](moe.md). Use the actual packed weights, same tensor scope and active-path budget.
* On 30B, [Table 3](https://arxiv.org/pdf/2606.00079#page=8) gives BitsMoE a **+2.80** seven-task lead over GEMQ but **−0.89** on the other six tasks once GSM8K is omitted. This is a sensitivity check. Keep the full panel. The two methods have complementary strengths worth testing.
* The released packed code requires CUDA and the offline encoder was not included. A decoded numerical reference on Intel would still test quality. Count porting effort before selecting this as the first project. A simpler route is to apply the first method to conventional scalar expert weights and use the whole routed mixture residual.

## Ranked alternatives and the test that decides each

The ranking is a judgment about a five-month, lightly supervised experiment program. The individual reviews below go deeper into each specialty and include additional candidate updates.

| Order | What to change in the stored or executed quantizer | Most informative comparison | Principal cost or risk |
|---|---|---|---|
| 1 | [Choose gate, up and down codes together](channel.md) | Same candidates, down column optimized only after choosing a pair, plus time-matched alternating updates | Strong block methods may already capture most of the effect |
| 2 | [Choose an early integer edit after accounting for the best later scales](recovery.md) | Give every arm exactly the same final scale solve | Repeated block replay and unstable fits |
| 3 | [Fit the actual MoE output](moe.md) and [test several routes](route.md) | Strong fixed-route joint fit, then live routing on new text | Sparse expert coverage, decoder port |
| 4 | [Jointly round recurrent state entries](cache.md) | Fix GGA allocation and change only rounding. Match total state bytes including queues | Particularly large reported gap, but repeated low-bit writes must also be efficient at decode |
| 5 | [Exploit off-diagonal curvature inside trellis tiles](vector.md) | Fixed code stream rate, same transforms and charged basis metadata, versus CPTC and YAQA | Viterbi implementation and actual basis storage |
| 6 | [Fit only reproducible activation corrections in FP4](fp4.md) | Same block scales, extra metadata and candidate menu as a strong MXFP4 control | Hardware emulation and large proxy-to-task discrepancies |
| 7 | [Preserve changes in a reasoner's closing preference](reasoning.md) | Matching the two endpoints independently, then actual strict answer accuracy | Repeated suffix gradients and long generation |
| Additional | [Score integer changes after reoptimizing all row scales](scalar.md) | Reoptimize one scale or refit all scales only after selection | Cheap, though the gain could vanish after a good start |

### What I would take out of the proposal list

* Broad claims about first combining expert errors, first closing-aware PTQ, first using Claude for PTQ, or first doing joint gate/up calibration. Strong precedents are linked in the relevant notes.
* An allocation search justified solely by the [earlier 64-trial synthetic test](../../research_opportunities/mixture_refit/README.md). That test favored simpler controls. It gives no model evidence about fitting alternative routes.
* Declaring success from a lower local squared error, calibration KL or a single mean. [FisherQuant Appendix C.2](https://arxiv.org/html/2612.33476) has a direct counterexample. On its target-domain Qwen3-8B experiment, adding Fisher clipping lowered KL while pass@1 fell from 69.17 to 63.33.

## How to spend five months and five to ten human hours a week

Treat the following as a proposed schedule. The elapsed-time assumptions should be reset after measuring one real block, one baseline checkpoint and one generation panel.

| When | What automated trials should return | Human decision |
|---|---|---|
| Weeks 1–2 | Reproducible ordinary and strong W2 baselines, packed round trip, cost per layer and one paired test of the exact conditional rule | Pick the grid and a realistic run budget. Stop any comparison with a mismatched decoder. |
| Weeks 3–5 | Four spaced layers, two independent calibration draws, identical candidates for joint, sequential and continuous-then-rounded rules, held-out residuals | Drop the method if cheaper controls tie. Move to the second candidate on the same cached blocks. |
| Weeks 6–9 | Whole 8B builds on new calibration draws, held-out development score, logit checks and limited free generation | Choose one rule. Keep secondary metrics visible. |
| Weeks 10–14 | Freeze the algorithm, run 70B and a different family with matching coverage. Add a second rate if it tests a specific prediction. | Decide if the gain survives scale, strong controls and real serialization. |
| Weeks 15–20 | Independent rebuilds, untouched leaderboard evaluation, task-level paired intervals, extra-device-hour baselines, memory and time ledger | Write the paper only around the reproducible improvement. Use remaining time for replication or a decisive failure case. |

Let Claude propose bounded code edits, find counterexamples, reproduce strong competitors and keep the trial ledger. [QDA, QuantForge and AutoQS](search.md) give concrete precedents, costs and failures. Use an equal-time simple proposer and reserve calls for actual controls. Keep the final benchmarks away from the search. A starting weekly split is one hour on failures, two on the best edit, one on independent reproduction and one on the next batch. Setup and paper writing may need more attention.

**Hardware assumptions.** Reuse activations and residuals as long as earlier weights are unchanged. Spread independent layer and candidate evaluations across devices, then rebuild with real upstream states. Prefer batched matrix products to huge numbers of tiny launches. Do not infer throughput from HBM. On a Max 1550 installation, for example, a PyTorch device can represent one tile rather than the full card, as the [ALCF PyTorch guide](https://docs.alcf.anl.gov/aurora/data-science/frameworks/pytorch/) illustrates. Confirm this locally before selecting chunk sizes. All device-hour figures in the memos are author hardware results or explicitly labeled estimates.

## Evidence and coverage

* [Method-by-method comparisons](evidence.csv) record 47 selected pairs, settings, raw differences, preferred direction, caveats and paper links. [Benchmark reanalysis](benchmarks.md) reconstructs [39 averages](means.csv) from [239 task cells](task_scores.csv) and explains why the weighting matters.
* [The source register](references.csv) links the papers to the memos that cite them. It covers 145 arXiv IDs, 31 OpenReview forums and one alphaXiv manuscript. Some versions overlap. These are cited identifiers, including background papers. They do not count full reads or independent replications. 105 arXiv IDs were outside the earlier 200- and 30-record indexes. Some anonymous submissions were read using saved primary texts or metadata when the live page required verification. No acceptance is implied.
* Title leads (workspace file `ptq/research_notes/method_search/title_leads.csv`) flag 648 of 90,756 unique 2026 IDs in the local [NLP arXiv snapshot](https://github.com/monologg/nlp-arxiv-daily/tree/master/docs), through 24 December. There are 601 outside the earlier two arXiv indexes. This is a permissive title screen. It includes false positives and misses papers found separately. [Forum signals](forum_signals.csv) are phrase counts in 349 available full texts among 351 records tagged LLM + PTQ. Mentions in references count. Use the links for verification.
* [screen.py](screen.py) rebuilds discovery tables using existing workspace snapshots. [references.py](references.py) indexes links and looks up titles from the snapshots. [panels.py](panels.py) recomputes the task arithmetic without external data. The selected comparison ledger was curated separately. These scripts do not run quantization.

Earlier 200-paper library (workspace file `ptq/README.md`) · [Scale-specific sources](../scale_discovery/scale_candidates.csv) · [Reviewer discussion index](../review_synthesis/README.md)
