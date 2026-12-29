# The Compression Tax: An Audit of How Post-Training Quantization Redistributes Safety and Fairness Failures in Open Language Models

[arXiv:2612.24159v1](https://arxiv.org/pdf/2612.24159v1#page=8) · Tables 3–4, pp. 7–8 and §4.5

**The seven flagged group contrasts all miss the multiplicity-adjusted threshold.**

Table 3 reports a Llama BBQ accuracy drop of 0.20 points under INT8 and 5.12 under NF4. Mistral instead has drops of 0.17 and −0.18. For Mistral NF4, the largest flagged RTP mean-toxicity contrast is −0.34 overall versus +10.76 on the sexuality slice. That slice has only 11 cases and a Holm-adjusted p of 0.2070, the smallest among seven displayed contrasts.

**Limit.** Mean toxicity uses scores scaled by 100. Rates have a different denominator. Selecting the largest observed slice magnifies noise. A failed test also cannot establish parity.

**Comparison to run.** Preregister group endpoints and correction families. Match prompts and decoding between precisions, publish discordant counts for binary outcomes and power the smallest subgroup before evaluating an independent sample.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
