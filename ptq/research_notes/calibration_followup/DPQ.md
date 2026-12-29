# Which predictions should a quantized model preserve?

[Yang et al., arXiv 2608.21019v1](https://arxiv.org/pdf/2608.21019v1). The paper studies whether the quantized model preserves the full-precision model’s decisions and distribution over options. A quantized answer can agree with the reference and still be wrong. Report agreement and accuracy separately.

## The intervention and its budget

[Algorithm 1 and §§4.1–4.2, pp. 4–5](https://arxiv.org/pdf/2608.21019v1#page=4) start from 512 ARC-Challenge and 512 SQuAD2 training candidates. The latter pool balances answerable and unanswerable cases. The full-precision model scores all 1,024 under the evaluation scoring rule. “Doubt” is one minus the difference between the two largest option probabilities. A high score thus identifies a close contest. The selected prompt includes the reference model’s top option or options. The rest of the calibration set comprises WikiText or random-QA anchors.

[Appendix D, pp. 18–20](https://arxiv.org/pdf/2608.21019v1#page=18) gives the key controls.

- At size 128, r75 comprises 96 high-doubt strings and 32 anchors. At r50 the split is 64 and 64. These fractions refer to strings. Different prompt and answer lengths can change their fractions of activation tokens.
- The GPTQ setup uses four bits, model sequence length 512, batch size one and activation ordering off by default. At 128 examples, 65,536 is the nominal token capacity if each string contributes at most one 512-position sequence. The actual number of nonpadding tokens requires the run traces. The evaluation limit is 2,048.
- The candidate-pool seed is 2027 and the calibration-file seed is 4242. The method requires additional offline candidate scoring. An RTX 5090 with 32 GB is reported, and exact GPU hours were not retained.
- The eight checkpoints are instruction models spanning 0.5B–8B. The evaluation consists of nine datasets, including 1,000 SQuAD2 examples. The model selects between two answerability options there. For multiple choice, only option tokens contribute to each score, with mean log-probability by default. [Limitations, p. 9](https://arxiv.org/pdf/2608.21019v1#page=9) discuss target alignment and free-form generation.

## Three comparisons with different conclusions

| Question | Evidence | Interpretation |
|---|---|---|
| Does the boundary recipe preserve SQuAD2 decisions? | [Tables 2 and 7, pp. 7 and 13](https://arxiv.org/pdf/2608.21019v1#page=13). Agreement rises from 0.7446 with WikiText to 0.8495 with r75. Jensen–Shannon divergence falls from 0.0387 to 0.0158. Boundary-random gives 0.8413 and 0.0174. | The agreement gain is 10.49 points versus WikiText and 0.82 versus boundary-random. The latter is the closer control for the selection signal. |
| Is r75 also best on broad multiple choice? | [Table 4, p. 8](https://arxiv.org/pdf/2608.21019v1#page=8). On six answerable tasks, r50 has agreement 0.8322 and divergence 0.0293. The r75 values are 0.8180 and 0.0324. Confidence-only leads the aggregate rank at 8.96. NF4 has the best displayed agreement, 0.8637. | Switching to r50 increases agreement by 1.42 points. Ranking six equally weighted measures and maximizing agreement are different objectives. |
| Does better reference agreement carry over to label accuracy? | [Table 10, p. 16](https://arxiv.org/pdf/2608.21019v1#page=16). On AWQ SQuAD2, r50 versus WikiText has agreement 0.8558 versus 0.8483 and accuracy 0.6324 versus 0.6474. | Agreement improves by 0.75 points while ground-truth accuracy falls by 1.50. This is an AWQ comparison, separate from the main GPTQ study. |

The r50 size sweep in Table 7 has SQuAD2 agreement 0.8245, 0.8140 and 0.8240 at 64, 128 and 256 strings. The reported sweep changes size at r50. It does not establish which size is optimal at r75. The stated seeds do not quantify variability over calibration draws.

## Why the boundary accuracy column needs a definition

[Section 3.1, p. 3](https://arxiv.org/pdf/2608.21019v1#page=3) defines a weighted decision-change risk and describes boundary-accuracy deviation in words. Tables 2, 6 and 7 label the latter AccΔ. I did not find a normalization formula for that column in the text I inspected. Two checks rule out reading it as the usual absolute difference of overall accuracies on the same examples.

1. **Agreement bound.** Each example’s correctness can change only if the predicted answer changes. With common nonnegative normalized weights, the absolute change of accuracy is at most the disagreement rate. The bound survives averaging over models. In [all 21 Table 7 rows](dpq_boundary.csv), AccΔ exceeds 1 minus agreement. For r75 it is 0.2125 versus 0.1505. The smallest excess across rows is 0.0620, far beyond four-decimal rounding.
2. **Leave-one-out check.** [Table 6, p. 13](https://arxiv.org/pdf/2608.21019v1#page=13) excludes Llama-3.2-1B. If the component metrics are ordinary equal-model means over the same remaining runs, the omitted value is eight times the Table 7 mean minus seven times the Table 6 mean. For r75 the implied AccΔ is 8 × 0.2125 − 7 × 0.0331 = **1.4683**. For the [eight shared rows](dpq_leave_one_out.csv) it ranges from 1.4683 to 1.7283. Rounding each mean to four decimals introduces at most 0.00075 in that subtraction.

A sum of class-conditional changes, a different scale or a different weighting scheme could yield these values. The results do not by themselves establish an arithmetic error. Until the scoring code or explicit formula is available, rely on agreement and divergence for the direct comparison. To resolve the question, recompute answerable and unanswerable recall changes, their absolute sum, their weighted average, and the answer-rate change from paired per-example files. Publish the denominators and aggregation for each. I did not locate the authors’ scoring implementation or per-example files in this check.

## Domain-shift control

Use a held-out calibration source with a similar label format but different subject matter. Preserve the answerable fraction, string formatting, token lengths and number of options. Compare random, high-doubt, low-doubt and confidence-only selectors on the same pool and multiple seeds. Evaluate in-domain SQuAD2-style questions, a new answerability domain and broad multiple choice. Choose the recipe on a development split. Report reference fidelity, correctness against labels and refusal behavior separately.

[Combined comparison and controls](README.md) · [Local arithmetic checks](validate.py)
