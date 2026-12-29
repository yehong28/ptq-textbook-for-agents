# When Timing Matters — Interleaved Cross-Block Post-Training Quantization

Coverage | Paper: pp. 1–36 of 36 in the archived text extraction, including references and appendices. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 12 author replies and 3 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=BidbgdJ7Vv#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=BidbgdJ7Vv) · [Chair](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=dTccL9yikG) · [Reject](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=eJDZtLm7uy)

## Does the next block see the repaired prefix?

The usual experimental question is which layers should be optimized together. This paper asks when to do it. Its sequential baseline is a simplified, weight-only, two-neighbor adaptation of cross-block quantization. ICBQ pauses after every K blocks, refines neighboring pairs against two-block output error, then recomputes the calibration activations from the start of the corrected network. The full version revisits a pair spanning the boundary between chunks. The minimal version visits each pair once (§3, pp. 4–5, Algorithms 1–2, p. 14).

The informative comparison is across three schedules. With ternary DBF on Mistral-7B, C4 perplexity falls from 31.10 sequentially to 16.95 with interleaving alone and 16.80 with boundary revisits. On Qwen3-8B the corresponding values are 5,752.90, 30.02 and 29.90 (Tables 1 and 3, pp. 7–8). The scale of the effect depends on how blocks are initialized. Without the preliminary fit, Qwen3-8B moves from 47.28 to 41.59 (Table 9, p. 36). The exceptional recovery partly reflects a particularly fragile starting procedure.

## What the reviews established

- [t3gb](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=RDWOo8c4D0) substituted the residual term back into the purported contraction result. With A = (1−τ^(L−1))/(1−τ), the bound in Eqs. 22–24 (p. 16) reduces to [1+ρ(1+γ+γ²)A]ε_sub. The boundary count cancels out, and this bound exceeds its sequential comparator for positive constants. The [authors agreed](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=bDT0iHD2lk). Proposition B.15 (p. 24) retains the count, but the observed aggregate contraction (§B.11, pp. 29–30) cannot certify the samplewise midpoint assumption. Rolling back a worse pair output does not guarantee an improved midpoint. The reply also clarifies the initially frozen full-precision neighbor and distinct prefix inputs in Eq. 5. Ternary symbols alone do not establish the stored bits per weight of the two-factor representation (Eq. 2, p. 3). [t3gb kept a 2](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=exzNdwdp2T). The [last response](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=UwkmpYyQxB) reports step counts on different hardware, leaving equal-time quality unresolved.
- [jBZF](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=YHi0XFh89q) questioned the emphasis on small boundary gains and extra optimization. [Two sequential passes](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=xjkjeb0V7K) still lost on all seven DBF models, including 27.10 versus 16.80 on Mistral. Together with the single-visit ablation, this weighs against optimization count alone. Recomputing activations still costs time. Table 5 (p. 32) reports a mean 1.21× time ratio over eleven models.
- [pYLd](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=9f3Rnn4HYN) asked how the schedule differs from iterative calibration, why it works and whether benefits persist at higher precision. The [reply](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=Km6UfrklmD) leaves four and eight bits open. Even at three bits the plain GPTQ baseline can win (Table 2, p. 8). [pYLd contemplated a 3](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=3VkyopmdTx) after the effort comparison, while the [authors acknowledged](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=HxRJ4e4K4e) that the theory addresses a secondary mechanism.
- [8tyc](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=ua1kru8Rae) asked about GPTQ, QEP and chunk size. Beyond the [timing distinction](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=cPe5XcO7ov), the authors extended Table 4 (p. 9). K = 2 improved on K = 4 on [all seven two-bit runs](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=ZEcf54cVFb) and [six three-bit runs with one tie](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=uHnuIsxhpv). [8tyc leaned upward](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=BaXiYEHN71) while suggesting caching corrected boundary activations. The [closing reply](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=j5PG4vlDel) does not establish the resulting speedup.

## What belongs in the textbook

The [chair rejected](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=dTccL9yikG) the paper with four recorded 2s despite two tentative upward signals. Preserve the insight that correcting earlier can change the inputs used to fit later blocks. Separate the evidence for that combined schedule from evidence for repeated boundary visits. A stronger experiment crosses early repair with fresh versus stale calibration inputs at fixed pair visits and reports equal-time results. The evaluation corpus also needs reconciliation between the C4 reporting and WikiText2 wording on pp. 31–32.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [t3gb](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=RDWOo8c4D0) | 80 | substantive | Substitutes the residual into the proposed contraction bound and revisits the remaining factor after the authors respond. |
| [pYLd](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=9f3Rnn4HYN) | 70 | substantive | Compares scheduling with iterative calibration and explicitly revises the evaluation as the authors narrow the distinction. |
| [jBZF](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=YHi0XFh89q) | 60 | substantive | Spots extra optimization as a competing explanation and asks how much the small boundary gains contribute. |
| [8tyc](https://openreview.net/forum?id=BidbgdJ7Vv&noteId=ua1kru8Rae) | 70 | substantive | Asks which comparison and chunk size isolate timing and updates after seeing the new controls. |

<!-- checked pages=1-36 reviews=all discussion=all -->
