# Foundation Reinforcement Learning — towards Embodied Generalist Agents with Foundation Prior Assistance

Coverage | Paper: pp. 1–18 of 18 in the archived text extraction, including references and any supplementary sections. Figure images omitted. The extraction flattens equations and table columns | Reviews: 4/4 | Discussion: all 13 author replies and 4 other comments, chair report and decision

[Manuscript](https://openreview.net/pdf?id=epZV1nykll#page=1) · [ICLR 2024 discussion](https://openreview.net/forum?id=epZV1nykll) · [Chair](https://openreview.net/forum?id=epZV1nykll&noteId=nt59LBz3CO) · [Reject](https://openreview.net/forum?id=epZV1nykll&noteId=PVaKKeLnyn)

## What kind of prior does the experiment actually need?

This is a comparison case from reinforcement learning. Quantization means reducing each action suggestion to a direction in {−1, 0, 1}, followed in some tests by random replacement (Fig. 5, p. 9). The target is an interface for transferring knowledge to embodied agents. Equation 2 (p. 6) combines a policy regularizer derived from generated videos, potential-based shaping from VIP visual values, and a large reward for task completion. Figures 2–4 (pp. 7–8) report perfect success on seven of eight simulation tasks within 200k online frames, and a revealing exception to the policy prior's benefit. A robot can drive a nail faster with its gripper if scoring ignores whether it used the hammer. Evaluate conformance to the intended skill separately from task completion.

The frame count starts after acquiring the priors. Pages 7 and 15–16 describe ten example videos per task to adapt Seer and one million DrQ-v2 replay frames per task to train inverse dynamics. The main comparison also uses simulator success labels. The claim of sample efficiency applies to downstream learning given these inputs.

## The reviews narrow the attribution

[zJMD](https://openreview.net/forum?id=epZV1nykll&noteId=rnHvYaEKT3) asks whether the gains come from in-domain data, whether all three signals matter, and whether a learned reward works. The [authors](https://openreview.net/forum?id=epZV1nykll&noteId=VCgNv6CxOR) acknowledge that the untuned generator failed. Its [separate example video](https://openreview.net/attachment?id=epZV1nykll&name=supplementary_material) was inaccessible. Their [task analysis](https://openreview.net/forum?id=epZV1nykll&noteId=fvCwZC9CIQ) suggests a productive test. Opening a door requires approaching it before moving away, and the value proxy can initially decline during approach. Compare the utility of directional advice on trajectories with and without such reversals. The [reviewer](https://openreview.net/forum?id=epZV1nykll&noteId=Wztc7b9mPJ) credits several improvements but challenges extrapolation to new tasks. The [revision](https://openreview.net/forum?id=epZV1nykll&noteId=FVMw4Ykzfd) softens that claim. A replay-only policy trained with matching data remains missing.

[AdQL](https://openreview.net/forum?id=epZV1nykll&noteId=PXYtmBaKGe) questions the familiar ingredients and weak controls. The [reply](https://openreview.net/forum?id=epZV1nykll&noteId=Efx7QRplbP) adds sparse-reward ALIX and TACO and a success classifier distilled from 50k labeled examples, with 1.7% false positives and 9.9% false negatives (Appendices A.1–2). Discard the impossible 110% ALIX drawer-close entry pending correction. The [authors](https://openreview.net/forum?id=epZV1nykll&noteId=N1nx2JtgMj) emphasize the framework's generality. The [reviewer](https://openreview.net/forum?id=epZV1nykll&noteId=7aS9I3ViGq) still disputes novelty after clarification, prompting a [defense of the decomposition](https://openreview.net/forum?id=epZV1nykll&noteId=ozoziOaI2u).

[rMFS](https://openreview.net/forum?id=epZV1nykll&noteId=lYHZrfmAEt) proposes testing VIP as the visual backbone. The [result](https://openreview.net/forum?id=epZV1nykll&noteId=qEuABeKdzq) is zero success in five environments. How one uses the same pretrained model matters. [x7U5](https://openreview.net/forum?id=epZV1nykll&noteId=Ik7SUo5lAT) favors separating guidance and shaping but [elicits](https://openreview.net/forum?id=epZV1nykll&noteId=klXz8KHcfc) that only the prior spans tasks. A [selection question](https://openreview.net/forum?id=epZV1nykll&noteId=8ptKgGW5pM) draws a [seven-task precedent](https://openreview.net/forum?id=epZV1nykll&noteId=Uwt4RMd287) and [higher soundness and confidence](https://openreview.net/forum?id=epZV1nykll&noteId=WjNBj2C6SI). The [chair](https://openreview.net/forum?id=epZV1nykll&noteId=nt59LBz3CO) credits early evidence for reinforcement learning with priors while finding the generalist claim premature.

## Check the appendix separately

Appendix A.5 replaces the return gap by distance to its maximizer before adding regularization. That replacement can change the optimizer. With prior action zero, negative return 3(a−1)² and unit penalty a², the optimum is 3/4. Equal weighting of the unregularized optimum and prior gives 1/2. The mixture-based policy bias argument requires more assumptions than the potential shaping result.

## Reviewer evidence

| Reviewer | Human-led (%) | Value | Evidence and limitation |
| --- | ---: | --- | --- |
| [zJMD](https://openreview.net/forum?id=epZV1nykll&noteId=rnHvYaEKT3) | 80 | substantive | Identifies task-specific null ablations and unmatched in-domain data, then checks the other replies and challenges a broad generalization. The requested direct control remains absent. |
| [rMFS](https://openreview.net/forum?id=epZV1nykll&noteId=lYHZrfmAEt) | 70 | substantive | Suggests a same-model alternative use of VIP and a narrower framing. The added backbone test still changes other components. |
| [AdQL](https://openreview.net/forum?id=epZV1nykll&noteId=PXYtmBaKGe) | 60 | mixed | Flags missing reward evidence and a thin baseline set, then revisits novelty. Simple replacement misdescribes shaping and regularization. |
| [x7U5](https://openreview.net/forum?id=epZV1nykll&noteId=Ik7SUo5lAT) | 70 | substantive | Separates the roles of two priors and follows up across reviews on task selection. Benchmark precedent leaves unseen tasks untested. |

<!-- checked pages=1-18 reviews=all discussion=all -->
