# How PTQ methods change the problem

The most useful way to compare quantizers is to ask which degrees of freedom each one buys. A method can change the rounding rule, the input basis, the reconstruction target, the set of weights stored at high precision, or the runtime format. Moving two of those at once makes a strong accuracy result difficult to attribute.

The [reviewed graph](method_edges.csv) contains 32 directed relationships between 40 works. Each row gives a source passage on both sides, the shared idea and the change. Its 15 comparison edges indicate a technical contrast. Explicit extensions, initializations, combinations, evaluations and concurrent work have separate labels. The graph is a selected reading path.

The [paper catalog](../paper_catalog.csv) is also the node table for [877 machine-matched bibliography links](citation_edges.csv). Edges point from **cited work to citing work**. For each of 94 saved texts the matcher searches after the references heading for an arXiv identifier or a normalized full title of at least 28 characters, including retained title variants. Matches can fall in appendices, bibliographies can omit identifiers, and different versions can cite later work. The two HTML-only papers have no outgoing reference scan as citing documents. Counts describe this collection alone. An exact match does not establish adoption.

## 2020–2023 · What can move after a rounding decision?

[AdaRound, pp.3–5](https://arxiv.org/pdf/2004.10568v2#page=3) relaxes individual rounding decisions. [BRECQ, pp.4–6](https://arxiv.org/pdf/2102.05426v2#page=4) changes the unit of reconstruction to a block, making errors inside that block interact. Both began with vision workloads. The transferable idea is the objective. Their runtime tables cannot price an LLM calibration job.

[OBC, §5](https://arxiv.org/pdf/2208.11580v2#page=7) asks how remaining weights should move once a coordinate is fixed. [GPTQ, pp.4–5](https://arxiv.org/pdf/2210.17323v2#page=4) makes that approach practical for large matrices by sharing column order across rows and delaying work outside the current block. [SpQR, pp.4–6](https://arxiv.org/pdf/2306.03078v1#page=4) protects individual exceptions. [OWQ, p.4](https://arxiv.org/pdf/2306.02272v4#page=4) protects whole columns. Counting high-precision values without their indices, padding and kernel layout favors more flexible exception sets.

A small implementation detail changes the interpretation of this family. In the [grid experiment](../research_opportunities/pilot/README.md), deferred updates leave the fitted grid for a later group dependent on block size. Many codes move, yet mean synthetic error changes little. Test the model effect before relying on code equality alone.

## 2022–2025 · Where should the dynamic range go?

[LLM.int8(), pp.4–5](https://arxiv.org/pdf/2208.07339v2#page=4) gives exceptional dimensions a separate computation path. [SmoothQuant, pp.3–4](https://arxiv.org/pdf/2211.10438v7#page=3) rescales activations and weights reciprocally. [AWQ, pp.3–5](https://arxiv.org/pdf/2306.00978v6#page=3) uses activation information to protect salient weight channels under weight-only quantization. Similar algebra supports different deployment formats.

[OmniQuant, pp.6–7](https://arxiv.org/pdf/2308.13137v3#page=6) explicitly initializes learnable scale and shift parameters from SmoothQuant and [Outlier Suppression+, pp.3–5](https://arxiv.org/pdf/2304.09145v3#page=3). This is stronger evidence for inheritance than a shared bibliography entry. Learnable clipping changes at the same time. An ablation should compare the initial transform, clipping alone, transform tuning alone and both at matched update counts.

[QuIP, §§3–5](../papers/2307.13304-quip.md) motivates spreading weight concentration. [QuaRot, pp.2–5](https://arxiv.org/pdf/2404.00456v2#page=2) brings rotations into the transformer computation, including activation and cache paths. [SpinQuant, p.1 and pp.4–6](https://arxiv.org/pdf/2405.16406v4#page=1) calls QuaRot concurrent and learns rotations. [FlatQuant, pp.3–5](https://arxiv.org/pdf/2410.09426v4#page=3) widens the choice to structured affine maps. Charge any unfused inverse or online operation to the actual inference path.

## 2024–2026 · Which error should the solver see?

[GPTAQ, pp.3–5](https://arxiv.org/pdf/2504.02692v3#page=3) handles a mismatch between the input of a partially quantized model and the original input. [QEP, pp.5–8](https://arxiv.org/pdf/2504.09629v3#page=5) constructs a corrected weight target usable by several solvers. [FOEM, pp.1–4](https://arxiv.org/pdf/2507.11017v2#page=1) studies the first-order term. [GuidedQuant, pp.1 and 19](https://arxiv.org/pdf/2505.07004v4#page=19) uses end-loss information and distinguishes caching from quantization.

Full correction can overshoot. In [CoreQ, Appendix C.2](discovery/CoreQ.md), one 3-bit Llama-2-7B configuration scores 9.36 perplexity without correction, 10.40 with full correction and 8.41 with the adaptive rule. The comparison holds one rounding procedure fixed. It does not establish that every implementation of asymmetric calibration loses. A fair control would choose a constant shrinkage coefficient on independent calibration streams and give each rule an equal validation budget.

[FragCal, Tables 11 and 31](../research_opportunities/fragcal/README.md) and [DRQ, Table 8](discovery/DRQ.md) also give reasons to test which distribution the error predicts. Changing the input distribution and changing the discrete search on fixed inputs are different interventions. Compare them on a third, common set of held-out activations.

## Three branches with different denominators

| Branch | Reading path | Unit to match |
|---|---|---|
| Vector codes | [AQLM, pp.3–5](https://arxiv.org/pdf/2401.06118v4#page=3) → [VPTQ, pp.4–6](https://arxiv.org/pdf/2409.17066v2#page=4). Compare [QuIP# stages](discovery/QuIP-sharp.md). | Stored bytes including codebooks, evaluation context and cost of all recovery stages. |
| KV cache | [KIVI, pp.4–5](https://arxiv.org/pdf/2402.02750v2#page=4) → [SKVQ, p.5](https://arxiv.org/pdf/2405.06219v3#page=5) and [KVTuner, pp.6–7](https://arxiv.org/pdf/2502.04420v5#page=6). [QJL](../papers/QJL.md) and [TurboQuant](discovery/TurboQuant.md) also address score distortion. | Allocated and resident bytes per sequence at matched prompt and generation lengths. Include the residual window. |
| Experts | [MC-MoE](../papers/MC-MoE.md) → [MC#, p.3](https://arxiv.org/pdf/2510.10962v1#page=3) is an explicit extension. [MoEQuant, p.4](https://arxiv.org/pdf/2505.03804v1#page=4), [EAQuant, pp.3–4](https://arxiv.org/pdf/2506.13329v3#page=3) and [AlphaQ, pp.3–4](https://arxiv.org/pdf/2606.04980v1#page=3) offer different responses to uneven expert evidence. | Total resident weights and routed bytes per token, with expert-level exposure counts and held-out route agreement. |

For FP4 hardware, [MR-GPTQ](../papers/MicroscalingFP4.md), [H-Scale, p.4](https://arxiv.org/pdf/2608.28113v1#page=4) and [FOCUS, pp.3–4](https://arxiv.org/pdf/2608.01847v1#page=3) move the decision to representable scales. [Schur Replay](discovery/Schur-Replay.md) makes another distinction between changing the score of a candidate and replaying subsequent rounding. Control the candidate set, scale grid and data before attributing a gain to curvature.

## Rebuilding

Run `python -B ptq/tools/build_catalog.py` followed by `python -B ptq/tools/build_genealogy.py`. The second program checks that every reviewed relationship has a machine-matched reference and valid paper IDs. Page numbers refer to the stored PDFs. Dates refer to first arXiv months, which can differ from the dates of the versions inspected.
