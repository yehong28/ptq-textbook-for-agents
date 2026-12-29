# Quantization Inflates Reasoning: Token Inflation as a Hidden Cost of Low-Bit Reasoning Models

[Primary paper, 2606.25519v2](https://arxiv.org/html/2606.25519v2). §§3–6, §§7.2–8, Tables 1–3 and Appendices B, D and E in HTML.

## A cost that final accuracy misses

[Tables 1 and 2](https://arxiv.org/html/2606.25519v2#S5) put Qwen3-30B-A3B-Thinking-2507 at 74.8% BF16 versus 74.7% GPTQ INT3 on the six-task macro average. Reasoning lengths rise by 19.0% averaged across task ratios. MBPP alone goes from 3,330 to 5,114 tokens, with accuracy falling from 89% to 84%.

§3 and Appendix D use g128 weight quantization, greedy vLLM decoding and H100s. Samples are 100 items per task with shuffle seed 42, except 30 AIME25 questions. §7.2 adopts math reasoning calibration. Appendix E groups by BF16 correctness, which allows the quantized answer to be wrong.

## Recomputed comparison

I joined the two tables by model, method and precision in [96 task comparisons](reasoning_cost.csv). Among 20 cases within one absolute accuracy point of BF16, 10 show over 10% longer reasoning. These are overlapping benchmark cells, not independent trials.

For an isolated reasoning span, equal decode time requires a tokens-per-second ratio of quantized length divided by BF16 length. The MBPP example thus needs **1.536×** before accounting for prefill, final answer, batching or cache pressure. §6’s separate serving intervention varies the reasoning budget at batch 64 with 1K-token prompts. Its first visible token follows the reasoning span.

## Follow-up

Cross the calibration mixture in [FragCal](../../papers/FragCal.md) with a fixed decode policy. Report duration per correct answer over all requests, joint-correct length ratios and truncation rates. If the joint-correct length effect vanishes, failures or censoring could explain much of the aggregate cost.

**Remaining checks** — Figures inspected via captions and discussion only. §7.1, Appendices A and C, raw outputs and hardware traces unchecked.
