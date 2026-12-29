# The Saussurean Representation Hypothesis — A Causal Account of Representational Structures in LLMs

Coverage | Paper: pp. 1–19 of 19 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 3/3 | Discussion: chair report and decision

[Manuscript](https://openreview.net/pdf?id=rSJzETMax8#page=1) · [ICLR 2027 discussion](https://openreview.net/forum?id=rSJzETMax8) · [Chair](https://openreview.net/forum?id=rSJzETMax8&noteId=OqLzxtG9NG) · [Reject](https://openreview.net/forum?id=rSJzETMax8&noteId=8kPvyRRvxX)

## A causal intervention can leave the explanation undecided

The authors propose judging localization by **which other abilities change** when a component associated with one category is perturbed. They also claim the resulting proximity gradient shows that relations constitute meaning and rule out explanations based on compression or shared reality (pp. 2–3, 8–9). These are separable contributions.

Equation 2 measures how far a category’s soft random-code distribution for one attention head departs from the category average. Averaging those KL divergences gives mutual information under a uniform category prior. Equation 3 ranks heads for a given category by that category’s **share** of a head’s total divergence. An informative generalist can rank below a weak specialist. Equation 4 then subtracts the selected category’s mean offset from **every token** before the output projection, preserving token-level deviations. Evaluation text is held out. The control shifts 30 sets of other heads matched by layer and count (pp. 4–6).

Same-script language damage correlates with phylogenetic distance at −0.53 and domain damage with Wikipedia link distance at −0.336 across pooled within-arm profiles (pp. 7–8). Russian-directed shifts harm Cyrillic Serbian more than Latin Serbian in all four models. For Polish the analogous Latin excess appears in three of four (Fig. 5, p. 15). This is evidence for surface form contributing, even with language identity fixed.

## What would distinguish the explanations?

[7TcG](https://openreview.net/forum?id=rSJzETMax8&noteId=YlyWGeXtrv) separates finding a feature from being able to remove it independently. Models that reuse lexical and syntactic computations predict spillover too. Matching the number of shifted heads leaves the magnitude of the change after the output projection uncontrolled. A stronger comparison would match each layer’s projected displacement norm, allowing for cancellation across heads, before comparing where the damage lands.

[4pv3](https://openreview.net/forum?id=rSJzETMax8&noteId=58TNh4kgsI) separates head selection, intervention and behavioral readout. Cross PMI and simpler activation or gradient rankings with offset shifts, mean replacement and zeroing. Test whether the distance gradient survives each pair of choices. Then repeat on factual questions and multilingual comprehension. A per-character loss increase alone cannot identify a loss of relational reasoning.

[HdJE](https://openreview.net/forum?id=rSJzETMax8&noteId=LntkIWKn7U) identifies additional dependencies. Geometry comes from residual states, intervention from head outputs (pp. 7, 18). The link reference is independent of model activations but drawn from the same 5,769 articles (p. 16). Independent topical judgments and explicit matching on vocabulary could better distinguish these explanations. The reviewer locates novelty in the directed damage profiles and domain testbed, citing prior amnesic probing and multilingual head pruning. Page 3 already acknowledges earlier language geometry. Comparing helpful and harmful head sets would sharpen the extension.

## Decision and missing evidence

The [chair](https://openreview.net/forum?id=rSJzETMax8&noteId=OqLzxtG9NG) rejects over legibility and broad assumptions, alleges extensive AI writing and mentions an author response. Neither archived note format contains that response. Page 9 discloses AI feedback on concepts and methods, coding and editing, excluding dataset generation and the central hypothesis. The chair’s impression cannot establish the extent of authorship or how the authors answered the controls. The methodological finding survives without the claimed exclusion of alternative explanations.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [4pv3](https://openreview.net/forum?id=rSJzETMax8&noteId=58TNh4kgsI) | 60 | substantive | Separates Equation 4 from standard ablation and asks for capability-level outcomes. Several controls are suggested without a discriminating predicted pattern. |
| [7TcG](https://openreview.net/forum?id=rSJzETMax8&noteId=YlyWGeXtrv) | 70 | substantive | Identifies the unmatched projected perturbation and traces the removability assumption to disputed premises. Its effect on the distance gradient remains unmeasured. |
| [HdJE](https://openreview.net/forum?id=rSJzETMax8&noteId=LntkIWKn7U) | 70 | substantive | Connects the two distinct representation spaces, shared source corpus and opposing effects of head pruning. The conjecture about common authorship of prior work is unverifiable here. |

<!-- checked pages=1-19 reviews=all discussion=all -->
