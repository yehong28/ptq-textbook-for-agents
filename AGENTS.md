# Post-training quantization

For weights `W[m,d]`, decoded `U` and token columns `X[d,n]`, set `E=W−U`, `H=XXᵀ/n`. Output loss `‖EX‖²_F/n = tr(EHEᵀ)` allows cancellation. If inputs also change to Z, compare WX with UZ. Check task quality separately.

For a single reference question, open the relevant topic. For a survey, follow the comprehensive reading instructions below.

For the written paper summaries, [choose a chapter](paper-index.html) or run `python -B lookup.py --list-chapters`. Use `--chapter agent/weights` or another listed ID, then combine conditions such as `--filter "Venue=ICML" --filter "Bits per weight<=4"`. Add `--json` for the matching passages and source rows. Choose `--scope all` to include screened records without write-ups.

For released code, use the [implementation guide](implementations/README.md) or `python -B lookup.py --code METHOD`. Compare the command's resolved options, tensor inputs, fitted grids and reload path before attributing a result to the paper's method. Quote the commit and line range. Keep source predictions, independent arithmetic and executed model results separate.

## Writing a methods section

For every methods paper, explain the proposed algorithm in execution order. Start with its objective and inputs. Compare each consequential operation in the paper’s **main body** with the executable lines in the released code path. Cite the paper’s equation, algorithm or section alongside the commit, file and lines. Trace the entry point and active configuration so a default, optional branch or helper cannot be mistaken for the operation the recipe runs. Use short literal code expressions when the operand, sign, reduction, branching condition or order matters.

Explain how those details determine what gets fitted, selected, updated, stored or read at inference. Identify mathematical equivalences across notation, genuine differences and choices the main body leaves open. Label appendix information separately. When executable source is unavailable, give the main-body algorithm and mark the code comparison unverified. Keep benchmark results, ablations, reproduction logs and review discussion outside the methods section. Write in third-person textbook prose.

## Comprehensive paper and review work

The user has expiring token budget and wants depth and full coverage. Use parallel readers on disjoint batches. Work through the entire requested corpus, including unpromising papers, conflicting evidence and accepted comparisons. Never silently replace the corpus with a shortlist. Spend the budget on reading and verification.

Read the manuscript to establish what the authors were trying to do, the intended setting, the method and the relevant evidence. Read each reviewer in full, then the replies, follow-ups, chair and decision. Separate the submission from rebuttal additions. Preserve useful verbatim reviewer passages with exact note links. State when the reviewer misunderstood the claim, when the authors changed it, and when the evidence remains inconclusive.

Use the [reading record](reviews/readings/README.md). Record actual sections or pages examined, each note covered, missing evidence and the effect on textbook claims. Keyword hits, summaries, automatically generated reports and downloaded files do not count as full reads. A paper with missing or unread sections stays incomplete. Resume from disk after interruptions and report counts by reading depth.

Add a [reviewer evidence table](reviews/reviewer-evidence.md) for every paper. Keep one row per official review with a rough human-led confidence estimate, a separate assessment of the substance, and the specific evidence and uncertainty. Look especially closely at 2027 reviews. Never infer provenance from year, fluency, style, score, reviewer confidence, or triviality. Inspect replies, flag sources and identify translations, drafting and analysis separately. Check what survives if uncertain reviews are removed. Refresh the reading ledger, chapter audit and reviewer index after changes. Rebuild the [cross-index](reviews/readings/lessons.md) with `python -B reviews/readings/lessons.py --refresh` after the reviewer index and run the numerical checks. Search the full rejection set with `python -B reviews/readings/lessons.py --chapter 3` or specify another chapter number and optional search terms.

| Problem | First read |
|---|---|
| W4A16, rounding order, GPTQ, AWQ | [Weights](core/weights.md) |
| W8A8, clipping, outlier channels | [Activations](core/activations.md) |
| Which tokens to fit on | [Calibration](core/calibration.md) |
| Inherited error, teacher choice | [Reconstruction](core/reconstruction.md) |
| Low-rank residual, SVD | [Compensation](core/compensation.md) |
| Equivalent basis, RoPE, folding | [Rotations](core/rotations.md) |
| Codebooks, additive codes | [Vectors](core/vectors.md) |
| Bit allocation, exceptions | [Mixed precision](core/mixed-precision.md) |
| Signs, ternary zeros | [Binary and ternary](core/binary.md) |
| QK logits, softmax, PV | [Attention](core/attention.md) |
| Stored K/V, decode drift | [Cache](core/cache.md) |
| MoE, routing and coverage | [Experts](core/experts.md) |
| Long solutions, stopping, caps | [Reasoning](core/reasoning.md) |
| Reliability, paired comparisons | [Evaluation](core/evaluation.md) |
| Choosing a research question, reviewer arguments, decisive controls | [Research judgment](core/research.md) |

Method or paper ID → `python lookup.py KIVI`. Tests use synthetic inputs. For review evidence, start with the [six research questions](details/research.md).
