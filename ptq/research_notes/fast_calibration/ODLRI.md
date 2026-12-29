# Assigning Distinct Roles to Quantized and Low-Rank Matrices Toward Optimal Weight Decomposition

[arXiv:2506.02077v1](https://arxiv.org/pdf/2506.02077v1#page=8) · §§4.3–4.4, Tables 2 and 5, pp. 7–8

**Selecting fewer outlier columns can help even when the correction rank stays fixed.**

Table 5 fixes Llama2-7B at a 2-bit main matrix and rank 256. With 4-bit low-rank factors, selecting 16 instead of 256 outlier columns lowers WikiText-2 perplexity from 6.46 to 6.33 and C4 from 8.52 to 8.27. The same direction holds with 16-bit factors. In Table 2 at 2.4 average bits, CALDERA plus ODLRI gives 6.33 versus 6.47 on WikiText-2.

**Limit.** The initialization comparison has a task exception. At that rank ARC-Easy slips from 66.35 to 65.49 as ARC-Challenge rises from 34.25 to 36.09. Selecting columns is distinct from changing rank or encoding cost.

**Comparison to run.** Vary the number of targeted columns at fixed rank and factor precision. Include a random subset with the same cardinality. Test whether the selected columns persist after changing the activation corpus.

[Reading index](README.md) · [Coverage ledger](reading_ledger.csv)
