# Accuracy Is Not Enough

The [design](https://openreview.net/pdf?id=TzQfv3ingA#page=3) fixes one mixed-precision weight-only format, q4_K_M, on Llama 3 8B Instruct and Phi-3 Mini. Seven prompts and three temperatures reuse the first 100 GSM8K and 50 high-school MMLU math questions. The 12,600 outputs are 84 configurations of 150 items. The [system message](https://openreview.net/pdf?id=TzQfv3ingA#page=12) asks for the answer alone. User examples are synthetic demonstrations of format, and the user template already ends with the answer marker.

## What we can recover from the counts

[Table 3](https://openreview.net/pdf?id=TzQfv3ingA#page=6) gives Phi-3 accuracy .344 → .373 and median length 262 → 337 characters. In [Table 5](https://openreview.net/pdf?id=TzQfv3ingA#page=15), extraction remains .9927, marker anywhere .6203 → .6222 and marker at the start of some line .4365 → .4390. Requiring exactly one nonempty line beginning with the marker gives .1073 → .0552. [Table 9](https://openreview.net/pdf?id=TzQfv3ingA#page=17) counts 213 losses and 49 gains, matching the decline from 338 to 174. Every prompt family loses some, three survive the reported Holm adjustment. Llama gains 58 net, with one-shot significant under that procedure. Phi-3's decline is also present under greedy decoding. Each nonzero temperature has one draw. Pairing by item, prompt and temperature still leaves dependence among uses of one item. The [exploratory length model](https://openreview.net/pdf?id=TzQfv3ingA#page=16) has nominal p-values from .010 to .354 under different clustering choices.

For an application requiring both correctness and this format, [Table 7](https://openreview.net/pdf?id=TzQfv3ingA#page=16) lets us derive a different answer. Among compliant Phi-3 outputs, accuracy rises from .343 to .448. The denominators shrink from 338 to 174. The only integer counts compatible with rounding those fractions are 116 and 78. Joint success falls from 116/3150 to 78/3150, about 3.68% to 2.48%. That is a descriptive reconstruction. The marginal tables do not identify which questions stayed correct and changed format. A paired transition table on four states per precision would.

## What each reviewer adds

[TVQe](https://openreview.net/forum?id=TzQfv3ingA&noteId=XwCG0IFpEu) values the prompt and temperature coverage but asks to reproduce standard accuracy, justify FP16 versus BF16, inspect both final tokenized prompts and move the instruction into the user turn. These are consequential given the [unverified system role](https://openreview.net/pdf?id=TzQfv3ingA#page=8) in Phi-3 and the unusually low baseline. An instruction allowing reasoning before a required final line separates verbosity from compliance. Prior evaluations already cover behavior beyond task accuracy. [pswd](https://openreview.net/forum?id=TzQfv3ingA&noteId=XMwamjskx0) accepts the divergence as evidence about formatting, questions the broader label and proposes fine-tuning. That last experiment tests repairability and need not precede validating the measurement. [1hQe](https://openreview.net/forum?id=TzQfv3ingA&noteId=RLKPPI8XpN) identifies overlapping work, asks for actual paired correct answers and questions extra content on the same line. The [appendix](https://openreview.net/pdf?id=TzQfv3ingA#page=15) explicitly concedes that the regular expression checks only a prefix and line count. A single line containing an answer followed by an explanation passes. A flattening of token probabilities is explicitly conjectural. [The chair](https://openreview.net/forum?id=TzQfv3ingA&noteId=3xe8dv033j) reports no rebuttal. [Reject](https://openreview.net/forum?id=TzQfv3ingA&noteId=1n9n5PnAHW).

**Reusable test.** Save what the model actually saw. Try an answer with an extra explanation on the same line, a bare correct answer after an already supplied marker, and a well-formatted wrong answer. Check each against the intended consumer. Report both marginal scores, joint success and same-item transitions before naming a broad capability.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [TVQe](https://openreview.net/forum?id=TzQfv3ingA&noteId=XwCG0IFpEu) | 70 | substantive | Follows prompt construction through tokenization and asks for the standard accuracy result alongside the format measure. |
| [pswd](https://openreview.net/forum?id=TzQfv3ingA&noteId=XMwamjskx0) | 60 | mixed | Separates formatting evidence from a broader interpretation. The proposed fine-tuning tests repairability and leaves measurement validity open. |
| [1hQe](https://openreview.net/forum?id=TzQfv3ingA&noteId=RLKPPI8XpN) | 70 | substantive | Checks how the regular expression treats extra same-line text and asks for paired actual answers. A concrete evaluation failure mode. |

<!-- checked pages=1-17 reviews=all discussion=all -->
