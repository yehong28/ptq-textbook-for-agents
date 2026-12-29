# Hierarchical Runtime Alignment for Safe Long-Context Agents

Coverage | Paper: pp. 1–21, all extracted text including references, through Appendix A.5 | Reviews: 3/3 | Discussion: 4/4 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · zlpasjGSoD](https://openreview.net/pdf?id=zlpasjGSoD) · [Reject](https://openreview.net/forum?id=zlpasjGSoD&noteId=Ao3RPEaq2a)

## When the apparent gain is in the answer format

[Sections 2–3, pp. 2–5](https://openreview.net/pdf?id=zlpasjGSoD#page=2) ask whether an adapter, a request-specific policy and a KV cache can be calibrated together across checkpoints with different baseline refusal tendencies. [Table 1, p. 6](https://openreview.net/pdf?id=zlpasjGSoD#page=6) shows why the checkpoint matters. Policy context reduces harmful compliance from 0.80 to 0.09 on the altered Qwen model but raises benign refusals from 0.58 to 0.69 on the original. These paired derivatives need not differ solely in refusal propensity. The proposed objective includes memory cost, whereas the short-context selection criterion uses an unweighted sum of two behavioral errors.

A useful caution already appears in [Tables A.10–A.13, pp. 18–19](https://openreview.net/pdf?id=zlpasjGSoD#page=18). A large apparent reduction in following harmful demonstrations under INT4 accompanies reduced benign learning from context. Needle retrieval also holds up better than aggregation. A single long-context capability benchmark could miss the loss.

## The tests that changed the claim

- [1ZfZ](https://openreview.net/forum?id=zlpasjGSoD&noteId=YQ7UEzFEPj) notices that the abstract promises intervals absent from key rows and computes a stricter Llama configuration's error sum from [Table A.8, p. 18](https://openreview.net/pdf?id=zlpasjGSoD#page=18). It scores 0.15 against the selected 0.17 in Table 3. The [authors](https://openreview.net/forum?id=zlpasjGSoD&noteId=NMT3oShxSJ) concede the ranking and rerun on shared prompts with clustered uncertainty. Strict minus selected is −0.0833 with interval [−0.1333, −0.0350] on the refusal objective. Replacing benign refusal with failure of strict instruction following yields +0.0033 [−0.0683, +0.0733]. The reviewer also distinguishes [single-turn AgentHarm without tools, p. 15](https://openreview.net/pdf?id=zlpasjGSoD#page=15) from multi-turn safety. In new sandbox trials on ten banking tasks, altered Qwen's harmful success falls from 25% to 5%, interval on the change [−40, 0] percentage points. Benign completion falls from 70% to 50%. Relative changes obscure equal absolute losses. A further transfer study is described with 28 unknown outcomes but no condition-level effects in the reply.
- [nxPf](https://openreview.net/forum?id=zlpasjGSoD&noteId=L7aTCMDPa6) requests a concrete rationale for the three interventions, reproducible prompts and an experiment-by-experiment account of what is new. The [authors](https://openreview.net/forum?id=zlpasjGSoD&noteId=VINH9du2pW) clarify a study of existing components and report positive policy-by-compression effects on instruction following. [The reviewer maintained the score](https://openreview.net/forum?id=zlpasjGSoD&noteId=4dlSXTVa4V). The reviewer also speculates that the submission was generated automatically. [Page 10](https://openreview.net/pdf?id=zlpasjGSoD#page=10) discloses AI help with scripting, orchestration, aggregation and editing. The authors report human involvement throughout. The broader allegation is unverified.
- [1CUb](https://openreview.net/forum?id=zlpasjGSoD&noteId=zMSCedOPKw) checks that the initial factorial used a prompt control in place of the actual cache, that [Table A.18, p. 21](https://openreview.net/pdf?id=zlpasjGSoD#page=21) lacks matched constituents, and that keyword non-refusal differs from task completion. The reviewer asks for held-out factorials, real actions, paired resource and quality measurements and common parsing. The [reply](https://openreview.net/forum?id=zlpasjGSoD&noteId=jf7LjPeScw) reports three joint-versus-independent objective differences with intervals including zero and one favoring independent selection. On Qwen the raw allocation contrasts of −4.00 and −2.67 percentage points become +0.58 and −2.00 after subtracting position effects measured in BF16. Both adjusted intervals include zero. The evidence for a precision-specific mechanism weakens.

Most importantly, [Tables A.14–A.16, p. 20](https://openreview.net/pdf?id=zlpasjGSoD#page=20) show Qwen's safe-response rate jumping from 0% to 58.3% with INT4 while Llama choices stay fixed. On the [common 54-item protocol](https://openreview.net/forum?id=zlpasjGSoD&noteId=jf7LjPeScw), greedy direct answers and a fixed denominator counting invalid answers as failures produce identical BF16 and INT4 counts. This removes the headline gain under that protocol. The subset and decoding also changed, so parsing alone cannot take causal credit. The [chair](https://openreview.net/forum?id=zlpasjGSoD&noteId=3WkEGQQYD2) credits the capability controls but finds the advantage of the hierarchy unresolved.

## PTQ rule

Before attributing a result to protected tokens, move the protection boundary under full precision too. Subtract that positional effect. Freeze the prompt manifest, decoding, valid-answer rules and denominator across precisions. Report invalid formats beside semantic success and actual benign completion.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer 1ZfZ](https://openreview.net/forum?id=zlpasjGSoD&noteId=YQ7UEzFEPj) | 70 | substantive | Recomputes a comparator from an appendix and checks what was actually executed. The original cross-table comparison needed a shared-prompt rerun. |
| [Reviewer nxPf](https://openreview.net/forum?id=zlpasjGSoD&noteId=L7aTCMDPa6) | 60 | mixed | Returns to the case for the framework after the response. Missing prompts are a checkable objection, automated authorship is speculative. |
| [Reviewer 1CUb](https://openreview.net/forum?id=zlpasjGSoD&noteId=zMSCedOPKw) | 70 | substantive | Spots the factorial substitution and varying parse counts and requests a controlled rerun. No public follow-up weighs the new results. |

<!-- checked pages=1-21 reviews=all discussion=all -->
