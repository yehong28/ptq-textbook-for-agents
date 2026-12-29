# The Misallocation of Precision in Quantized Language Models

Coverage | Paper: pp. 1–19, all extracted text including references and appendices A–L. Plot images are represented by captions and extractable labels. Additional experiments described as appendices M–P are in the replies only here | Reviews: 3/3 | Discussion: 14/14 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · FvwT42QPDE](https://openreview.net/pdf?id=FvwT42QPDE) · [Reject](https://openreview.net/forum?id=FvwT42QPDE&noteId=e9oGoIatZq)

## What a restoration measures

[§3.1–3.2, p. 3](https://openreview.net/pdf?id=FvwT42QPDE#page=3) starts each trial with a fresh NF4 model, restores one attention or MLP module to FP16, and counts recoveries **among examples correct in FP16 and wrong under NF4**. This estimates the value of that intervention in an already damaged system. It can detect a good place to compensate for damage anywhere. In [§4.3, pp. 5–6](https://openreview.net/pdf?id=FvwT42QPDE#page=5), even rerunning the unpatched model on a differently padded subset recovers some examples. The authors measured this null before testing 192 comparisons. That is worth copying. Thirteen reorderings of the same examples provide evidence about execution variability, with less information about new inputs than 13 independent samples would.

The second objective is a budget decision. [Table 2, p. 8](https://openreview.net/pdf?id=FvwT42QPDE#page=8) protects two attention modules and four MLPs, 788.5M weights in either arm. There are 64 candidate sublayers across 32 blocks, despite the paper's repeated 6/32 shorthand. REST-6 repairs 53.8% of ARC forward flips and HESS-6 repairs 7.7%. The corresponding whole-set accuracies are 77.4% and 73.4%, versus 74.4% for plain NF4. GSM8K repair rates of 60.7% and 14.3% coexist with accuracies of 81.2% and 81.4%. A good diagnosis on the selected errors need not improve a user's outcomes.

## Tests prompted by the reviews

**[LtD8, 1](https://openreview.net/forum?id=FvwT42QPDE&noteId=ZRM5SFeSAA) questioned utility and the comparator.** The [diagnostic clarification](https://openreview.net/forum?id=FvwT42QPDE&noteId=aeJABj1KKM) is credible in part. [§4.1, p. 4](https://openreview.net/pdf?id=FvwT42QPDE#page=4) already identifies the GPTQ checkpoint as a separately calibrated artifact, so a direct contest against it across tables would be weak. But Fig. 1 labels HESS-6 as current practice although the introduction says neither GPTQ nor ResQ ranks layers that way. The [authors withdrew that attribution](https://openreview.net/forum?id=FvwT42QPDE&noteId=W127AEwce3). [Recomputing the trace on task prompts](https://openreview.net/forum?id=FvwT42QPDE&noteId=EfJScVwRzZ) changed one selection, with 2/39 ARC flips repaired versus 21/39 for REST-6. That largely addresses input corpus choice. Only REST-6 sees which answers were correct. [LtD8 retained the rating](https://openreview.net/forum?id=FvwT42QPDE&noteId=JnJi2e5wPj) for limited demonstrated utility and weak baselines.

**[LTNt, 3](https://openreview.net/forum?id=FvwT42QPDE&noteId=5JUh1JEpf6) valued the controls and tested what survives depth and selection.** [§4.5, p. 6](https://openreview.net/pdf?id=FvwT42QPDE#page=6) gives rank correlation −0.497, falling to −0.212 after adjusting for depth. [The reply](https://openreview.net/forum?id=FvwT42QPDE&noteId=fMpxeIOiLA) reports that within MLPs the trace correlates 0.995 with depth. Comparing attention with MLP at identical depth gives 24 inverted pairs in 32, but changes the component type. [The hook clarification](https://openreview.net/forum?id=FvwT42QPDE&noteId=lwjTnrd5ng) explicitly excludes the inputs of the output and down projections. A single post-normalization input energy is a coarse proxy even for local reconstruction.

The [split-half answer](https://openreview.net/forum?id=FvwT42QPDE&noteId=ESN3oBICqe) finds a held-out ARC advantage of 13.6 points over composition-matched HESS-6 for mean individual recovery. A [combined task-curvature and perturbation score](https://openreview.net/forum?id=FvwT42QPDE&noteId=uT2tXwAclK) has positive association with recovery but unstable ranks. This also leaves the direct local activation-weighted error requested by the reviewer untested. [The reporting correction](https://openreview.net/forum?id=FvwT42QPDE&noteId=kmtQPAEJIw) supersedes [Appendix B, p. 13](https://openreview.net/pdf?id=FvwT42QPDE#page=13). Twenty-five MLPs pass the GSM8K threshold under the measured null. There is still no significant interaction of component class and task.

**[VnmZ, 2](https://openreview.net/forum?id=FvwT42QPDE&noteId=2S9AKZJiYC) exposed the gap between a repair site and a damage source.** [Re-probing 24 candidates](https://openreview.net/forum?id=FvwT42QPDE&noteId=iZ6a0PnEm8) across four changed backgrounds yields mean rank correlation 0.762, yet −0.071 inside the original top six. A compressed range may explain that instability. Shared top-six membership falls to three under one background. The authors accordingly withdraw unique localization. Their [task-Hessian check](https://openreview.net/forum?id=FvwT42QPDE&noteId=4EUGPUuwLB) also falls short of their stated 0.90 reliability threshold. It does not support declaring existing allocators backwards.

[Appendix K, pp. 18–19](https://openreview.net/pdf?id=FvwT42QPDE#page=18) has just one random draw with equal parameter count. [The larger matched control](https://openreview.net/forum?id=FvwT42QPDE&noteId=rtaTxBpXVf) samples 100,000 sets but evaluates mean individual recovery. Held-out advantage over random excludes zero only on ARC. [The authors also retract](https://openreview.net/forum?id=FvwT42QPDE&noteId=JUSAGDY4zt) the categorical task split because the intervals for HellaSwag and MMLU allow ARC-sized damage and per-example records are unavailable there.

## The missing accounting

[§4.9, p. 9](https://openreview.net/pdf?id=FvwT42QPDE#page=9) reports 24 repaired ARC flips on Mistral, 29 newly broken answers and unchanged accuracy. [The net-effect reply](https://openreview.net/forum?id=FvwT42QPDE&noteId=XdkroOzocM) also reports Llama ARC as 21 repairs, seven breaks and net +15. The two counts alone cannot reconcile either result. Count gains on previously **both-wrong** examples too, then reconcile to the paired whole-set difference for the same run. The Mistral reply separately reports improved MATH accuracy versus NF4.

The [chair](https://openreview.net/forum?id=FvwT42QPDE&noteId=JOK5OfJIsw) stresses the difference between scoring individual candidates and evaluating the assembled model. Keep the textbook's two-direction intervention. Add a held-out test of the assembled set, including every correctness transition. Predict which repairs will survive a changed background before running that test.

## Reviewer evidence

[How to read the estimates](../../reviewer-evidence.md) · A 50% estimate means the origin of the reasoning is unclear.

| Reviewer | Human-led (%) | Value | Evidence and limitation |
|---|---:|---|---|
| [LtD8](https://openreview.net/forum?id=FvwT42QPDE&noteId=ZRM5SFeSAA) | 60 | mixed | Challenges practical use and comparator choice, although some checkpoint details were in the submitted text. |
| [LTNt](https://openreview.net/forum?id=FvwT42QPDE&noteId=5JUh1JEpf6) | 70 | substantive | Distinguishes depth and selection effects from the underlying association. The adjusted correlation offers a concrete check. |
| [VnmZ](https://openreview.net/forum?id=FvwT42QPDE&noteId=2S9AKZJiYC) | 70 | substantive | Separates where a repair works from what caused the initial damage. Re-probing under changed backgrounds tests the distinction. |

<!-- checked pages=1-19 reviews=all discussion=all -->
