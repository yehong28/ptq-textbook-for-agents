# Boost Post-Training Quantization via Null Space Optimization for Large Language Models

[arXiv:2506.11044v3](https://arxiv.org/pdf/2506.11044v3#page=8) · Tables 2 and 4, p. 8, §4.4 decomposition comparison

**The apparent benefit of null-space projection depends on the calibration source and endpoint.**

On LLaMA3-8B at three bits, GPTQ with Wiki calibration moves from 18.74 to 13.85 Wiki perplexity and 35.74 to 27.18 C4 perplexity after Q2N. Calibrating on C4 gives smaller Wiki gains, 19.83 to 17.55, and C4 improves from 23.08 to 20.20. In that C4 row RACE falls from 35.12 to 34.26 while MMLU rises from 29.93 to 32.09.

**Limit.** Table 4 instead uses LLaMA3.1-8B, reporting 142.84 versus 3.35 seconds on the down projection for SVD and Q2N decomposition. These are component timings, with different final quality.

**Comparison to run.** On each fixed activation pool compare equal-rank SVD and approximate subspaces. Measure output drift under a third corpus, the change in selected directions across draws and full conversion time.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
