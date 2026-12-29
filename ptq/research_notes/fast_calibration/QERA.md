# QERA: an Analytical Framework for Quantization Error Reconstruction

[arXiv:2410.06040v2](https://arxiv.org/html/2410.06040v2#S4.SS3) · §§4.1 and 4.3, Tables 3–4 in versioned HTML

**An exact low-rank objective can lose to its approximation on held-out perplexity.**

For Llama-3.1-8B at 4.25 reported weight bits and rank 32, WikiText-2 perplexity is 8.78 without correction, 8.45 with LQER or QERA-approx and 8.33 with QERA-exact. The corresponding six-task mean accuracies are 61.53, 61.75, 61.68 and 62.05. On Phi-3.5-3.8B at 3.25 bits and rank 64, exact instead gives 20.37 versus 17.99 for approximate.

**Limit.** Ranks change with precision. Table 3 labels its final column 80B in HTML even though the abstract refers to 70B. The numbers here avoid that ambiguous column. The fine-tuning branch of the paper uses another protocol.

**Comparison to run.** Compare exact and approximate corrections at fixed rank and actual factor storage. Sweep calibration size with held-out perplexity and instruction accuracy. Check if a lower fitted loss generalizes under a source change.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
