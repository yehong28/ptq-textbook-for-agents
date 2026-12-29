# ParoQuant · v2

[arXiv:2511.10645 v2](https://arxiv.org/pdf/2511.10645v2#page=8) · §4, Fig. 3, Table 2

**Mechanism.** Scale channels in a group and rotate disjoint channel pairs in successive stages. Groupwise linear quantization uses the same group structure.

**Reported result.** Across the four reported reasoning models and four tasks, average accuracy is 61.9% for ParoQuant, 59.5% for AWQ, 61.0% for QTIP and 62.8% for FP16. The AWQ difference is 2.4 percentage points. Each AIME set contains just 30 problems.

**Test to run.** Resample problems within task while keeping systems paired. Separate scaling-only from rotation-plus-scaling at equal optimization cost. A reversal after excluding AIME would limit a broad reasoning claim.

**Unchecked.** Generation replications, task weighting details and independent throughput.
