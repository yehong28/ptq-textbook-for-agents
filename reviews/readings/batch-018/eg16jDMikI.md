# Softmax Reparameterization For Output-Head Quantization

Coverage | Paper: pp. 1–32, all extracted text including references and appendices A–J. Some formula and table layouts are fragmented. Later revisions described in discussion are absent here | Reviews: 3/3 | Discussion: 20/20 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · eg16jDMikI](https://openreview.net/pdf?id=eg16jDMikI) · [Accept](https://openreview.net/forum?id=eg16jDMikI&noteId=7Crb6KfUUa)

## A symmetry changes rounding, but what does that buy?

Subtract the same vector from every row of a vocabulary matrix. For any hidden state, linear logits all shift by one constant, so softmax is unchanged. The finite grid subsequently used for rounding need not respect this symmetry. [Eqs. 1–5](https://openreview.net/pdf?id=eg16jDMikI#page=3) restrict the vector to a multiple of the mean row and choose among 14 coefficients by validation KL after quantization. Zero and ordinary centering are included. [Appendix B](https://openreview.net/pdf?id=eg16jDMikI#page=15) restores the shared term before nonlinear soft-capping. Keeping a tied input embedding unchanged requires an independent output copy.

[Table 2](https://openreview.net/pdf?id=eg16jDMikI#page=6) gives Phi W4 AW-MSE KL of 0.936 unshifted, 0.577 centered and 0.256 selected. On XGLM centering already wins. [Tables 4–5](https://openreview.net/pdf?id=eg16jDMikI#page=8) show how Phi can improve despite larger logit errors. Most additional error falls on extremely improbable outputs, while high-probability error falls. The bins partition a Fisher approximation, checked against actual KL. [Appendix C](https://openreview.net/pdf?id=eg16jDMikI#page=16) replicates on previously untouched articles and reveals regressions on BLOOM Hindi and Arabic under some quantizers. [Table 14](https://openreview.net/pdf?id=eg16jDMikI#page=20) tests stronger GPTQ calibration. [Appendix J](https://openreview.net/pdf?id=eg16jDMikI#page=30) explicitly distinguishes nine-model unequal search budgets from a 91-versus-91 candidate comparison on SmolLM3.

## When a persuasive answer changes the claim

[1fFx](https://openreview.net/forum?id=eg16jDMikI&noteId=KiuYgJZFxV) liked the symmetry and sensitive metric but asked how many bits the proposal saves at equal quality for the whole model. [The first response](https://openreview.net/forum?id=eg16jDMikI&noteId=4KLEWQ0g4S) gave a W8-decoder Phi example. At an illustrative KL ceiling of 0.15, selected W4 fits where ordinary W4 fails, saving 0.160 whole-model bits per parameter against a separately stored W5 head. W5 still has lower KL. In [the follow-up](https://openreview.net/forum?id=eg16jDMikI&noteId=K5YVrl41Ax), the reviewer asked whether those resources would do more elsewhere. [The authors](https://openreview.net/forum?id=eg16jDMikI&noteId=58Iv90cCtp) conceded the tied Phi deployment adds 0.30 GiB and benefits depend on output traffic in low-batch decoding. This leaves the global allocation question open. [The reviewer asked to publish the limits](https://openreview.net/forum?id=eg16jDMikI&noteId=PQpv3Beb3f), and [the authors described revisions](https://openreview.net/forum?id=eg16jDMikI&noteId=69XjUPScyV).

[The next challenge](https://openreview.net/forum?id=eg16jDMikI&noteId=7JJRzDAfyo) separated speed from quality. The 10.8% latency saving on [pp. 6–7](https://openreview.net/pdf?id=eg16jDMikI#page=7) comes from packing W4 against BF16. [New 256-token A10G results](https://openreview.net/forum?id=eg16jDMikI&noteId=8ZZ6k5QxEr) put shifted and plain W4 at the same 4.085 seconds, with KL falling from 0.0910 to 0.0347. Plain W5 costs 4.127 seconds for KL 0.0250. W8 costs 4.236. [An untied K2 example](https://openreview.net/forum?id=eg16jDMikI&noteId=6Xt1rLzp84) counters the claim that independent heads must be negligible, yet its 9.4% weight saving also comes from compression. [1fFx requested the W5 comparison in the abstract](https://openreview.net/forum?id=eg16jDMikI&noteId=5AGNIj9KUY). [Applying the method to W5 too](https://openreview.net/forum?id=eg16jDMikI&noteId=jHdICtDn0n) lowers its KL to 0.00918. This is a particularly useful control because the new idea works on the alternative as well. After [a first revision](https://openreview.net/forum?id=eg16jDMikI&noteId=VDz8gM2UAi), [renewed objection](https://openreview.net/forum?id=eg16jDMikI&noteId=NW23u8MUcj) and [removal of speed claims](https://openreview.net/forum?id=eg16jDMikI&noteId=8z7fW1pjSZ), [1fFx accepted the claims while retaining a weak reject position on significance](https://openreview.net/forum?id=eg16jDMikI&noteId=d3KjAsrSs8). [The authors defended relevance](https://openreview.net/forum?id=eg16jDMikI&noteId=KVZn8VkDJc). The numeric score history is uncertain.

## Two other paths to stronger evidence

- [A4XN](https://openreview.net/forum?id=eg16jDMikI&noteId=WHyH6wOF2s) asked why the coefficient varied and whether quantized decoder states change it. [The reply](https://openreview.net/forum?id=eg16jDMikI&noteId=qUmkpjLrfU) reports matching transferred and reselected coefficients for W8 Phi and W4 Qwen while refitting the head quantizer. The Qwen GPTQ interval spans zero. A predictor of the preferred coefficient remains open. [A4XN maintained support](https://openreview.net/forum?id=eg16jDMikI&noteId=2254tKbXsd).
- [Fks1](https://openreview.net/forum?id=eg16jDMikI&noteId=sPlKIqSkA7) worried about tails. [Three diagnostics](https://openreview.net/forum?id=eg16jDMikI&noteId=UJTHXPrHFj) separate conditional token probability, rarity in fitting articles and unusually damaged positions. Phi GPTQ rare-token NLL improves, unseen-token uncertainty spans zero and the 99th-percentile KL drops from 0.559 to 0.244. On Qwen, mean improvement can accompany worse common-token NLL. [Fks1 confirmed satisfaction](https://openreview.net/forum?id=eg16jDMikI&noteId=3tJxF8Wu2w).

The [chair](https://openreview.net/forum?id=eg16jDMikI&noteId=LcoKCoJLCi) leaned toward acceptance. The [authors' revision summary](https://openreview.net/forum?id=eg16jDMikI&noteId=jTAGi0AWwI) references Appendix K. This archived PDF ends at J and still carries the earlier abstract. Attribute added experiments and revisions to discussion.

## Carry forward

Hold the format fixed to identify what the idea changes. Then compare against the nearest better-quality alternative at the actual system budget. A reviewer can become convinced of the effect and still reasonably doubt how often it changes anyone's decision.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [1fFx](https://openreview.net/forum?id=eg16jDMikI&noteId=KiuYgJZFxV) | 70 | substantive | Insists on whole-model savings at equal quality and explains why the narrowed revision is defensible. |
| [A4XN](https://openreview.net/forum?id=eg16jDMikI&noteId=WHyH6wOF2s) | 70 | substantive | Identifies a shift in decoder states as a testable reason for changing the fitted coefficient and updates on the reply. |
| [Fks1](https://openreview.net/forum?id=eg16jDMikI&noteId=sPlKIqSkA7) | 60 | substantive | Raises tail risk. The reply adds several useful distinctions but the reviewer's own follow-up is brief. |

<!-- checked pages=1-32 reviews=all discussion=all -->
