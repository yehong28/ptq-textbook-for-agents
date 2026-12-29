# Channel-group Hierarchical Allocation for Mixed Precision

Coverage | Paper: pp. 1–23, all extracted text including references and appendices. Mask and video illustrations are represented by extracted labels and captions | Reviews: 3/3 | Discussion: 5/5 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · jKVexf3iJ2](https://openreview.net/pdf?id=jKVexf3iJ2) · [Reject](https://openreview.net/forum?id=jKVexf3iJ2&noteId=9madnGZbzG)

## A bad allocation and a good replacement are different claims

[Appendix B.5, pp. 18–19](https://openreview.net/pdf?id=jKVexf3iJ2#page=18) makes the strongest case for studying allocation. With 20% of channel groups in MXFP8, flat global ranking leaves 95 of 224 Llama module–layer pairs entirely in HiF4. Exchanging just four groups between modules at fixed count moves WikiText-2 perplexity from 8.4245 to 8.3814. A second search finds beneficial transfers within a module. These are existence results selected on perplexity. Neither establishes that the proposed rule picks those swaps on fresh examples.

CHAMP uses squared calibration gradients times squared quantization errors on 128 adjacent features. [Eqs. 3–9, pp. 4–5](https://openreview.net/pdf?id=jKVexf3iJ2#page=4) first allocate by module sensitivity and inverse size subject to caps, then redistribute by layer sensitivity. [Section 4.4, pp. 5–6](https://openreview.net/pdf?id=jKVexf3iJ2#page=6) rounds the resulting counts, reserves half locally rounded down, and pools the remainder across layers of a module. Weight and activation precision match. Query and key masks are reconciled by favoring groups sensitive in both. [Appendix A, pp. 13–14](https://openreview.net/pdf?id=jKVexf3iJ2#page=13) proves preservation at the continuous ratio stage. Even a layer allocated one group gets zero guaranteed local choices before pooling.

## What the reviewers could and could not confirm

- [K2xu](https://openreview.net/forum?id=jKVexf3iJ2&noteId=yEz41VO2mA) valued the swaps and ablations but asked for realized masks, a same-granularity global control, hardware costs and uncertainty on independent models, prompts and seeds. [The reply](https://openreview.net/forum?id=jKVexf3iJ2&noteId=GZjf87Fiz7) acknowledges that initial layer allocations change. The compute-weighted FP8 shares of 25% and 29% at nominal 20% come from [Table 4, p. 9](https://openreview.net/pdf?id=jKVexf3iJ2#page=9). The idealized 3.20 versus 3.10 times BF16 applies only to quantized modules. Neither final layer deviations nor measured costs appear. A small Wan VBench gap may reflect a saturated motion score, yet frame fidelity and perceptual quality still require separate claims.
- [bJan](https://openreview.net/forum?id=jKVexf3iJ2&noteId=TlxOA1ekFQ) liked the coupled masks and challenged novelty, missing MicroMix and MixLLM, inconsistent gains, video ablations and the absence of runtime evidence. After [requesting a rebuttal](https://openreview.net/forum?id=jKVexf3iJ2&noteId=SareTNqaXY), the reviewer received [an explanation](https://openreview.net/forum?id=jKVexf3iJ2&noteId=XKYzC35ych) of differing formats and granularities and the shared HunyuanVideo QKV exemption. Those differences explain why direct comparisons would mix effects. FGMP itself uses 128×128 blocks and independent decisions, so it also changes more than allocation. The [follow-up](https://openreview.net/forum?id=jKVexf3iJ2&noteId=s4eiYNK0Ec) explicitly found the distinction helpful and kept the score pending measurements and component tests. [Tables 5–6 and §B.4, p. 17](https://openreview.net/pdf?id=jKVexf3iJ2#page=17) document eight video prompts, one seed and BF16 boundary steps. [Table 12, p. 23](https://openreview.net/pdf?id=jKVexf3iJ2#page=23) tests components on Llama alone.
- [hsDD](https://openreview.net/forum?id=jKVexf3iJ2&noteId=LD6yDO20Wv) saw that the [tuning proxy, pp. 14–16](https://openreview.net/pdf?id=jKVexf3iJ2#page=14) would favor global top scores without constraints, exactly the rule the method was designed to improve. [The authors](https://openreview.net/forum?id=jKVexf3iJ2&noteId=RsD9X01mL0) concede this and distinguish cheap tuning from downstream quality with interactions. They cite component ablations again, leaving simpler quotas and capped global ranking untested. The proxy selected a 0.40 cap at ratio 0.20 according to the tables, despite conflicting prose on p. 16. Setting the cap equal to the budget **forces uniform module ratios** under exact continuous conservation. It scores 63.85 versus 63.19 selected, a larger change than the 0.44 gain over FGMP. Also specify how ratios above a fixed cap are feasible in [Table 9, p. 20](https://openreview.net/pdf?id=jKVexf3iJ2#page=20).

## What survives

[The chair](https://openreview.net/forum?id=jKVexf3iJ2&noteId=MCjFUfvLuX) saw a plausible motivation and little new evidence for the particular rules or speed. Keep the 1.07-point gain at 10%, the reversal at 50% and the frame-fidelity results in [Tables 9–11, pp. 20–22](https://openreview.net/pdf?id=jKVexf3iJ2#page=20). For a new allocation idea, hold granularity, coupling, score and exact integer budget fixed. Try uniform quotas, capped ranking and the full hierarchy. Measure the final mask after every constraint. If uniform quotas tie the proposal across calibrations, the useful discovery may be the cost of concentration itself.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [K2xu](https://openreview.net/forum?id=jKVexf3iJ2&noteId=yEz41VO2mA) | 70 | substantive | Identifies realized masks and a global selector at the same granularity as controls for the hierarchy. Asks about independent units of variation. |
| [bJan](https://openreview.net/forum?id=jKVexf3iJ2&noteId=TlxOA1ekFQ) | 60 | substantive | Identifies specific omitted competitors and revisits whether the module effects are adequately explained. Limited independent checking. |
| [hsDD](https://openreview.net/forum?id=jKVexf3iJ2&noteId=LD6yDO20Wv) | 70 | substantive | Works through the tuning proxy and finds that it would favor the unconstrained competitor. This challenges the specified decision rule. |

<!-- checked pages=1-23 reviews=all discussion=all -->
