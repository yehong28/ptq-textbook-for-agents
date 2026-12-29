# When Lower Reconstruction Loss Hurts: Distributionally Robust Refinement for Low-Bit LLM Quantization

[Primary paper, 2610.11226v1](https://arxiv.org/html/2610.11226v1). §§3.2–3.3, §4, Appendix C, Tables 8 and 10 and the surrounding methods in Appendices D.2 and E.1–E.4, HTML.

## What the refinement buys

[§3.2 and Appendix C](https://arxiv.org/html/2610.11226v1#S3) penalize large errors in directions poorly represented by calibration. The method edits codes on a fixed grid. For dense models, 512 activation vectors score changes and two separate sets of 256 check them. Search can raise reconstruction loss by up to 3% for GPTQ or 1% for other initializers.

[Table 8](https://arxiv.org/html/2610.11226v1#A4) compares Llama-3.2-3B-Instruct W3A16 g128 on seven tasks. GPTQ rises from 55.83% to 60.24%. Unrefined AWQ is 61.69%. The strongest listed initializer, ParoQuant, goes from 62.97% to 63.45%. Refined RTN improves the average while losing four tasks.

§4.1 uses 128 × 2,048 WikiText2 positions plus 64 Pile validation samples. Table 10 gives 233.24 s for GPTQ refinement including integration on one A800 80 GB, excluding base quantization and parameter search. Appendix E.4 fixes generation at 128 tokens.

## Why compare objectives

The strongest relative recovery starts with an unusually weak model. To isolate the effect, match starting checkpoints, candidate edits and validation trials across reconstruction only, robust refinement and a weight-distance penalty. Apply all three to GPTQ and ParoQuant. Report the change on held-out C4, on each downstream task and at natural generation lengths per [the reasoning study](reasoning-cost.md). A benefit confined to weak initializers would make this a targeted repair.

The [MaCa](MaCa.md) paper links lower output reconstruction error with improved accuracy. Here §4.5 explicitly tests lowering reconstruction error alone. These claims can coexist because changing data coverage and searching more codes on the same data are different interventions.

**Remaining checks** — Proofs, plotted points, hidden validation trials, implementation and exact seed variance.
