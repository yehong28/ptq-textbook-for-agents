# The Calibration Forward Is Part of the Artifact: Build Nondeterminism and Calibration-Execution Sensitivity in Weight-Only LLM Quantization

[Primary paper, 2612.26652v1](https://arxiv.org/html/2612.26652v1). §§1–5, end of §6.5, §§7–9 and Appendices A–B in HTML.

## What varies even when the seed is fixed

§3.1 specifies Llama-3.1-8B-Instruct, asymmetric GPTQ W4A16 g128, static activation order, one H20 per build, PyTorch 2.14, Transformers 5.24 and llm-compressor 0.15. The variable-length condition used 2,048 samples in fixed order, roughly 1.17 million tokens.

- [Tables 1–3](https://arxiv.org/html/2612.26652v1#S4) show 221/224 packed tensors changed across default builds. Disabling cuDNN attention alone gave 0/224. The first difference appeared at layer 0’s attention output projection.
- Same-revision builds A4 and A5 recovered the single target on 78% and 20% of 50 prompts at 130K. Corresponding 32-document perplexities were 3.527 and 3.536. Exact variable tracking fell from 35% to 8% on 100 prompts (§4.6).
- [Table 4](https://arxiv.org/html/2612.26652v1#S5) fixes 262,144 tokens. The 4K-minus-16K retrieval contrast was +48 points under default dispatch and −4 with flash only. The interaction interval covers prompt resampling on one stream.

Appendix A says code and data were unreleased at submission. §8 flags missing per-cell kernel traces. Qwen’s paired evidence covers tensors only.

## A test for the calibration project

Before [changing the length mixture](MaCa.md), run two independent builds per backend with the same token IDs, masks, positions and order. Record the selected kernels. Trace the first unequal layer, then compare identical prompts with fixed scoring and separately resample calibration streams. A byte difference without a repeatable downstream gap weakens the behavioral concern. Reversing the ranking on a held-out stream weakens the claim that one length is intrinsically better.

**Remaining checks** — Most of §6 and Appendix C. No independent builds or release checks.
