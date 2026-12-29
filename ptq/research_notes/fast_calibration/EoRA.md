# EoRA: Fine-tuning-free Compensation for Compressed LLM with Eigenspace Low-Rank Approximation

[arXiv:2410.21271v6](https://arxiv.org/pdf/2410.21271v6#page=7) · Table 2, p. 7 and kernel discussion, p. 9

**A low-rank correction recovers 11.45 GSM8K points at W3. Its execution cost depends on fusion.**

For Llama 3 8B at W3, adding rank-128 EoRA to GPTQ changes WikiText-2 perplexity from 15.64 to 10.06, ARC-C from 20.90 to 31.74, MathQA from 22.37 to 29.11 and GSM8K from 0.45 to 11.90. ApiQ reaches 10.79 on the latter. At W4, EoRA and ZeroQuant-V2 both reach perplexity 6.80, yet GSM8K is 30.70 vs 31.23. The authors describe speedups over FP16 of up to 1.4× for fused rank-128 W3, against 1.7× before adding compensation.

**Limit.** The speed claim is from the authors’ prose. It does not determine throughput for another batch or sequence length. W3 plus factors increases the storage budget.

**Comparison to run.** Hold packed bytes and input batch constant across EoRA, [LQER](LQER.md) and a denser weight grid. Time the residual kernel both fused and separate.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
