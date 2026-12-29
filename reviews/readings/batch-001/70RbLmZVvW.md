# SafeQ — Safety Alignment Preserving Post-Training Quantization for Language Models

Coverage | Paper: pp. 1–20 of 20 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: all 3 author replies and 0 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=70RbLmZVvW#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=70RbLmZVvW) · [Chair](https://openreview.net/forum?id=70RbLmZVvW&noteId=0lSkivpQk0) · [Reject](https://openreview.net/forum?id=70RbLmZVvW&noteId=9H5tUmIMQM)

## Safety knowledge and refusal are distinct outcomes

SafeQ tries to preserve an instruction model’s existing alignment through compression. It retains OmniQuant’s learnable clipping and, for quantized activations, its equivalent transformations. Each block minimizes squared error on ordinary text and negative log cosine similarity on a separate safety calibration set (Eqs. 4–6, p. 4 and Algorithm 1, p. 15). The safety term rewards alignment of block outputs with a single reference model. The paper assumes the reference already behaves safely (§4, p. 9).

The experiment establishes a narrower finding. At W4A16, average multiple-choice SafetyBench accuracy improves over OmniQuant on three instruction models. On Llama-3.1-8B it goes from 72.67 to 74.43, still below FP16 at 77.67. On Qwen2.5-7B the corresponding scores are 81.73 and 81.77, while general utility falls from 69.75 to 69.37 (Table 2, p. 6). The seven-dimension average also hides reversals. On Llama-2-7B-Chat, the average rises from 56.72 in FP16 to 57.74 with SafeQ, even as the illegal-activities category falls from 58.77 to 56.07 (Table 4, p. 18).

## What the reviewers asked the authors to separate

- [Lt89](https://openreview.net/forum?id=70RbLmZVvW&noteId=upCC3nuLau) asked whether the model actually declines harmful requests without refusing more benign requests. The [reply](https://openreview.net/forum?id=70RbLmZVvW&noteId=0BWtnpqW79) points to illustrative examples and MT-Bench. An instruction-following win rate can change for many reasons. Neither measure estimates the two requested rates. Lt89 also specified three equal-budget arms, ordinary-data MSE, both datasets with MSE and both with SafeQ’s split objective. Varying a positive safety weight at W3A16 (Tables 12–13, p. 20) changes the contribution of the second dataset and its loss together.
- [hb1r](https://openreview.net/forum?id=70RbLmZVvW&noteId=lURbAu6L7K) asked where the safety loss is applied, how examples include responses, how variable the improvements are, and what calibration itself costs. The [authors](https://openreview.net/forum?id=70RbLmZVvW&noteId=9S9jVXQyXl) specify the full block output and 128 segments of 2,048 tokens. Response inclusion and segment assembly remain unclear. Fitting on a 24 GB device supplies no incremental time or memory comparison. Tables 6–7 on p. 19 measure serving. The reply distinguishes alignment recovery after fine-tuning from preservation and identifies the single-reference difference from CAQ/AAQ, without measuring that advantage.
- [F1kq](https://openreview.net/forum?id=70RbLmZVvW&noteId=cOqe6doVL8) identified a priority claim contradicted by the paper’s own discussion of AAQ (pp. 2, 9), unjustified scaling to 405B and narrow baseline coverage. The [reply](https://openreview.net/forum?id=70RbLmZVvW&noteId=u8ScNg048V) agrees to retract priority and scaling claims. It correctly points out that utility and safety knowledge share the instruction checkpoints. The perplexity evidence comes from different, pretrained models, including a substantial W4A4 gap on Llama-2 WikiText, 20.11 versus DuQuant’s 6.45 (Table 1, p. 5).

## What survives

The [chair](https://openreview.net/forum?id=70RbLmZVvW&noteId=0lSkivpQk0) recommended rejection over evaluation, generalization and distinctiveness. The new comparisons and generation tests were promised. Keep the result about safety knowledge. To establish behavioral preservation, score paired generated responses for both unwanted compliance and unwarranted refusal, with uncertainty across calibration draws. Report which individual decisions changed even when the two rates look stable.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [hb1r](https://openreview.net/forum?id=70RbLmZVvW&noteId=lURbAu6L7K) | 60 | substantive | Locates ambiguity in where the safety loss applies and which response tokens it includes. No separate implementation check. |
| [F1kq](https://openreview.net/forum?id=70RbLmZVvW&noteId=cOqe6doVL8) | 70 | substantive | Checks priority against the paper’s own AAQ discussion, eliciting a retraction of the claim. Scaling remains a separate question. |
| [Lt89](https://openreview.net/forum?id=70RbLmZVvW&noteId=upCC3nuLau) | 70 | substantive | Asks for benign refusal rates to distinguish alignment preservation from indiscriminate refusal. The cited utility benchmark does not identify that effect. |

<!-- checked pages=1-20 reviews=all discussion=all -->
