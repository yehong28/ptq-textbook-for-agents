# Shared or Independent? A Controlled Study of Transform Search in LLM Quantization

Coverage | Paper: pp. 1–40, all extracted text including references and appendices. Several tables have interleaved columns in the extraction | Reviews: 3/3 | Discussion: 1/1 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · Y0lMnZf9XH](https://openreview.net/pdf?id=Y0lMnZf9XH) · [Reject](https://openreview.net/forum?id=Y0lMnZf9XH&noteId=0dpN4WelBa)

## A fitting question that can actually be isolated

A shared rotation restricts attainable solutions. Could that restriction help a finite search even after it disappears? [Equation 1 and Table 1, pp. 3–4](https://openreview.net/pdf?id=Y0lMnZf9XH#page=3) rotate each projection’s input coordinates, project rows to scaled ternary codes, undo the rotation and install BF16 effective weights. Only QKV change. Both routes alternate projection with orthogonal Procrustes fitting. S shares Q and K for 12 rounds, copies the same rotation into separate variables, then fits independently for 32. C begins independently and resets the solver’s stopping state at the same boundary. Copying preserves every installed weight before subsequent repair or fitting. [Proposition 1 and §A.5, pp. 13–15](https://openreview.net/pdf?id=Y0lMnZf9XH#page=13) prove feasible-set inclusion and exact-arithmetic descent. Neither predicts which finite trajectory wins.

[Table 7, p. 20](https://openreview.net/pdf?id=Y0lMnZf9XH#page=20) gives 19 lower negative log-likelihoods for S across 24 comparisons. Adjusted intervals favor S in 18, C in four and neither in two. OPT and Llama favor S throughout. Ouro favors C at both random starts. [Table 11, p. 24](https://openreview.net/pdf?id=Y0lMnZf9XH#page=24) matches solver time within 5% for 330 of 336 layer and start pairs in an additional control, excluding work past the selected endpoint. This verifies a particular comparison. Two-start independent search beats S on both corpora for every identity-start pairing [in Table 3](https://openreview.net/pdf?id=Y0lMnZf9XH#page=6), and the bootstrap conditions on fixed fits.

## What the reviewers saw beyond a clean control

[ZW69](https://openreview.net/forum?id=Y0lMnZf9XH&noteId=AcbSj3xM0A) credited the empirical result and the unusually careful exclusions. Three further questions remained.

- Does pooling Q and K matter beyond copying one branch’s warm start or coupling any pair temporarily? [Historical Table 29, p. 38](https://openreview.net/pdf?id=Y0lMnZf9XH#page=38) reports similar installed Llama error for QK and QV prefixes, 0.038873 and 0.039193, with very different losses, 2.714 and 2.941. Repeat under the main solver with random starts. The historical FP32 procedure and current stabilized one have different repair and stopping behavior.
- Does an aggregate proxy hide a local failure? At Ouro R1, weight error, diagonal input-weighted error and projection-output reconstruction all favor S while confirmation NLL is 0.02481 worse [in Table 5](https://openreview.net/pdf?id=Y0lMnZf9XH#page=8). On a *different* confirmation cohort, swapping Q alone from C into S changes NLL by −0.03343 versus −0.03254 for all changes [in Tables 19–20](https://openreview.net/pdf?id=Y0lMnZf9XH#page=30). Check whether Q reconstruction itself deteriorated in the consequential layers. The [matched-amplitude direction test](https://openreview.net/pdf?id=Y0lMnZf9XH#page=26) compares S with multistart M and changes K. It cannot answer this Q question for S versus C.
- Can the claimed endpoints be reproduced? The reviewer could not access the promised numerical archive. Check final proposals, FP64 retries and selected states through repair and casting. For rank-deficient K, ask whether different orthogonal completions actually change the installed tensors before demanding a new fit.

[RKGz](https://openreview.net/forum?id=Y0lMnZf9XH&noteId=Lvf0fuwXU8) praised the competing diagnostics but wanted clearer route names, full-precision context, description of recurrent Ouro, more starts, a deployable choice rule and evidence across bit widths and other quantized components. [Table 4](https://openreview.net/pdf?id=Y0lMnZf9XH#page=7) illustrates the difficulty. Ouro R1 has higher normalized HellaSwag accuracy with S, 63.50% versus 62.72%, despite worse C4 loss. [Appendix E](https://openreview.net/pdf?id=Y0lMnZf9XH#page=37) finds a small confirmed Llama gain from choosing endpoints by depth, unresolved on Qwen where whole-schedule selection wins.

[JZqq](https://openreview.net/forum?id=Y0lMnZf9XH&noteId=CfGrEit0Ga) wanted a clearer motivation and fitting description, SGD and rounding controls, activation-aware fitting, other layer pairs and formats. Activation-aware *measurements* already appear in [equations 16–17](https://openreview.net/pdf?id=Y0lMnZf9XH#page=17). The fit remains weight-only. The reviewer’s regularization suggestion is a hypothesis. [JZqq’s follow-up](https://openreview.net/forum?id=Y0lMnZf9XH&noteId=XlX2Ag7EYn) and the [chair report](https://openreview.net/forum?id=Y0lMnZf9XH&noteId=pOAy66L3oK) confirm no author response.

## Transferable correction

An experiment can isolate a real effect yet leave its mechanism and value open. Cross the sharing partner with a one-way transfer of the same initialization, then repeat the winning contrast inside a compact representation. ZW69’s storage calculation matters even before timing. Three dense square rotations at backbone precision already occupy the space of three square projections. Factoring them changes the search space. The [earlier packed path](https://openreview.net/pdf?id=Y0lMnZf9XH#page=40) and TWLA transfer pilot provide no general deployment win.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [ZW69](https://openreview.net/forum?id=Y0lMnZf9XH&noteId=AcbSj3xM0A) | 70 | substantive | Checks whether QK versus QV survives the main protocol and identifies the gap between reconstructed BF16 weights and deployed arithmetic. |
| [RKGz](https://openreview.net/forum?id=Y0lMnZf9XH&noteId=Lvf0fuwXU8) | 60 | substantive | Questions which scheme a practitioner can choose given conflicting metrics. Other requests concern naming and presentation. |
| [JZqq](https://openreview.net/forum?id=Y0lMnZf9XH&noteId=CfGrEit0Ga) | 60 | substantive | Asks how the sharing result interacts with rounding and other layer pairs. Maintains a scope objection despite added evidence. |

<!-- checked pages=1-40 reviews=all discussion=all -->
