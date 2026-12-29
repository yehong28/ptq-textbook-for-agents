# Audio Tokens as a Budgeted Resource — Marginal-Utility Allocation for Scalable Audio Representations

Coverage | Paper: pp. 1–32, all extracted text including references, through Appendix F.5 | Reviews: 3/3 | Discussion: 1/1 archived responses and comments, chair report and decision

[ICLR 2027 manuscript · vfIATPmlVJ](https://openreview.net/pdf?id=vfIATPmlVJ) · [Reject](https://openreview.net/forum?id=vfIATPmlVJ&noteId=Ky5KizbrmW)

## Which part of the allocator needs work?

A frozen residual vector quantizer can send more refinement layers for some frames than for others. [§3.3](https://openreview.net/pdf?id=vfIATPmlVJ#page=5) separates learned marginal acoustic value, a running price for code indices and a hard feasibility check. [Appendix A.5](https://openreview.net/pdf?id=vfIATPmlVJ#page=16) counts byte-rounded indices and depth runs for each candidate prefix, reserving room for one minimum-depth frame. Common expert maps and headers cancel against the matched fixed-depth reference. This is the serialized size of a sequence cut at that frame. Independently packetizing each prefix would be a different cost model.

The most useful experiment is the ladder in [Tables 11–13](https://openreview.net/pdf?id=vfIATPmlVJ#page=19). With the same D = 4 online allocator and reduced dwell, learned utility changes Log-STFT by −1.2062%, random permutations worsen it by 1.75–1.80% and measured latent utility gives −1.3892%. Full-utterance allocation with measured latent utility gives [−4.6748%](https://openreview.net/pdf?id=vfIATPmlVJ#page=20). This puts the gain from replacing the predictor at 0.183 percentage points under that allocator. The remaining 3.286 points mix information horizon, constraints, switching and optimization. Measured latent utility is itself a proxy. [Page 21](https://openreview.net/pdf?id=vfIATPmlVJ#page=21) also explains why the quoted online and offline oracle-capture percentages use incompatible averaging and different controllers.

## What the reviewers changed

- [j7BE](https://openreview.net/forum?id=vfIATPmlVJ&noteId=28KDfBMZVe) wants a greedy or residual heuristic with the **same** exact guard. The shuffles establish that assignments carry information but disrupt both layer and time. Start with identical predictions, switching cost and guard, vary the decision rule, then grant lookahead without relaxing prefix limits. Only then relax to a terminal limit. This splits the practical algorithm gap from the cost of the service promise. In [Table 2](https://openreview.net/pdf?id=vfIATPmlVJ#page=7) the locked online system has no observed overrun in 800 evaluations, yet increases distortion by 0.55% at D = 3.
- [mmEx](https://openreview.net/forum?id=vfIATPmlVJ&noteId=iefCxxlaH5) asks whether the effect crosses backbones and audio domains, and requests a visible allocation trace. A useful example would align transient energy, assigned depth, cumulative side bits and audible errors. The [20-listener comparison](https://openreview.net/pdf?id=vfIATPmlVJ#page=31) is offline. Speech improves by 3.52 points, while music, environment and pooled intervals include zero. EnCodec's higher absolute PESQ here is a comparison of codecs, separate from fitting the controller to another backbone.
- [XEd1](https://openreview.net/forum?id=vfIATPmlVJ&noteId=xClVKwcGoG) questions causality, incremental value, missing BAMU comparisons and buried definitions. [§3.2](https://openreview.net/pdf?id=vfIATPmlVJ#page=5) explicitly confines semantic normalization to offline speech. Acoustic decisions remain content-dependent online. The stronger latency objection survives. [Appendices A.4–A.6](https://openreview.net/pdf?id=vfIATPmlVJ#page=15) condition the policy on a supplied utterance-specific target and use a 500 ms majority-expert buffer. [Table 15](https://openreview.net/pdf?id=vfIATPmlVJ#page=23) estimates 736–745 ms startup. Processing faster than playback excludes final packing and parsing. The [reviewer's follow-up](https://openreview.net/forum?id=vfIATPmlVJ&noteId=5TRsvzyF5K) acknowledges extra experiments but retains objections on magnitude and clarity.

The [chair](https://openreview.net/forum?id=vfIATPmlVJ&noteId=AtRhEy4zKB) accepts the semantics clarification and credits new BAMU, EnCodec, simpler baseline and gap analyses. Author replies are absent, so those comparisons cannot be inspected. The chair finds no consistent advantage over simpler allocation and limited perceptual reach. [Page 10](https://openreview.net/pdf?id=vfIATPmlVJ#page=10) reports author AI use for debugging, bookkeeping, figures and language.

## What transfers

Compare a learned score with measured local gains *inside the actual budget policy*. If that swap barely helps, test another policy before training a better predictor. Keep per-prefix feasibility, mean distortion and startup latency visible as separate outcomes.

## Reviewer evidence

| Reviewer | Human-led estimate (%) | Value | Evidence and limits |
|---|---:|---|---|
| [Reviewer j7BE](https://openreview.net/forum?id=vfIATPmlVJ&noteId=28KDfBMZVe) | 70 | substantive | Identifies the three-way ambiguity in the oracle gap and holds feasibility constant for the heuristic control. Supplies no direct decomposition. |
| [Reviewer mmEx](https://openreview.net/forum?id=vfIATPmlVJ&noteId=iefCxxlaH5) | 60 | mixed | Connects the limited perceptual reach to the single-backbone protocol. The summary confuses fixed and variable depth. |
| [Reviewer XEd1](https://openreview.net/forum?id=vfIATPmlVJ&noteId=xClVKwcGoG) | 60 | mixed | Returns to compare additional experiments with the original concern about effect size. Initially conflates offline semantics, frame allocation and buffered execution. |

<!-- checked pages=1-32 reviews=all discussion=all -->
