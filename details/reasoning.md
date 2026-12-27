# Reasoning PTQ | answer quality, stopping and trace drift

**First comparison.** Report paired pass rates at identical token caps, stop rules and grading settings, including all attempts. Separate cap hits, extraction failures and verified wrong answers. Then test the budget and replay a common prefix. A shorter output or a changed token alone is insufficient evidence of a better solver.

## Freeze the experiment

Capture one record per `(problem ID, prompt variant, trial, build, cap)`. Keep model and ancestor revision, exact tokenized input, chat template, reasoning mode, quantized tensor families and exceptions, calibration ID, sampler, random seed, maximum new tokens, context limit, absolute positions, stop token IDs, finish reason, generated token count, parsed answer, grader version and verdict. Separate prompt truncation, context exhaustion, answer cap and EOS. Preserve missing or invalid attempts with reasons.

Start with original precision, a quantizer-disabled round trip and one changed precision family at a time. Compare weight only, activations with fixed weights, KV only and the joint build when supported. [Quantization Hurts Reasoning? §3.1 and Table 1](https://arxiv.org/abs/2504.04823v2) varies precision configurations across mathematics, science and code. Keep tasks and model families separate before pooling. A change of reasoning fine-tune or tokenizer is a separate treatment.

## Triage by observable failure

| Observation | Test on the same problems | Interpretation limit |
| --- | --- | --- |
| More cap hits | Increase both builds' caps and count recovered, still-capped and newly failed attempts | More tokens may allow a second solution or a reversal |
| More unparsed completions | Blindly audit a fixed sample with a prespecified fallback grader | Report both parser and audited results |
| More complete wrong answers | Compare first changed high-impact decision at a shared prefix | A token change can be a paraphrase |
| Later damage on long attempts | Hold tokens fixed and compare exact versus quantized KV at matched positions | Free decoding mixes cache age with different prefixes |

**Derived protocol.** Report unconditional pass, completion and parse rates and conditional accuracy among completed attempts. The latter has a changing denominator. Pair losses and gains by problem. Treat repeated seeds, translated variants and alternate budgets as dependent within problem. Show matched-budget changes before averaging. A common seed does not guarantee corresponding sampled tokens after the distributions separate. Only reuse a longer run as its shorter prefix if decoding has identical prefix behavior and no budget-dependent changes. Apply the actual stopping and grading rule to the shortened attempt.

## Locate a change without inventing a cause

1. Replay identical prompt and continuation token IDs through each model with fixed positions. At a selected decision compare teacher-token log probability, top-two margin, rank of the expected continuation and KL from the teacher distribution. Remove dropout and check the scorer's next-token shift. Compare both teacher-generated and candidate-generated prefixes. Label the prefix source.
2. On an authorized, observable output trace, use explicit complete candidate answers and an independent verifier. Distinguish an earlier valid solution followed by a contradictory final answer from a timeout, formatting error or incidental appearance of the reference number. If only final answers are available, leave intermediate attribution unknown.
3. Restore one suspected layer family or state representation and rerun the full paired cases. A corrected local margin tests a mechanism. A recovered graded answer tests its practical effect. Repeat on a disjoint set before recommending that exception.

**Evidence boundaries.** [Quantization Meets Reasoning §§3.1.2–3.1.3](https://arxiv.org/abs/2505.11574v4) uses aligned step format to classify errors. Introducing alignment training changes the model. [Quantized Reasoning Models Think They Need to Think Longer §§4.2 and 5.1](https://arxiv.org/abs/2606.00206v1) distinguishes reaching a correct solution before reversing it and separately tests marker penalties. Word matches cannot establish reversal. Any decoding intervention needs matched original and quantized controls because it can also block useful self-correction.

Run [reasoning.py](../checks/reasoning.py) with Python and NumPy. Synthetic pass rate rises from 1/6 to 2/6 when the cap doubles. Scoring only completions at the shorter cap gives 1/4. Three marker hits miss the one verified reversal. Stop at the strongest supported statement about grading, cap sensitivity or common-prefix drift if no intervention restores answers.

[Core ideas](../core/reasoning.md) · [Probe](../checks/reasoning.py) · [Paper index](../papers/reasoning.md)
