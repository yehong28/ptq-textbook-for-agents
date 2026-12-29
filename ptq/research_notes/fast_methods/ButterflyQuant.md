# ButterflyQuant · v3

[arXiv:2509.09679 v3](https://arxiv.org/pdf/2509.09679v3#page=15) · Method p.4 and Table 3

**Mechanism.** The butterfly stages consist of independent two-channel rotations with learnable angles. Each stage stays orthogonal by construction. Suppression of heavy tails is a diagnostic for this parameterization.

**Reported result.** LLaMA-2-7B QK activation kurtosis falls from 12.4 without rotation to 5.8 for Hadamard and 3.5 for ButterflyQuant. These are raw kurtoses with Gaussian reference 3. The reported overall 8.2 before rotation differs from the simple four-row mean 8.8.

**Test to run.** Request layer weights for the aggregate. Test whether held-out quantization error actually tracks the kurtosis drop after matching clipping. Equal kurtosis does not determine a distribution.

**Unchecked.** Aggregation weights, task-level transfer of this diagnostic, execution.
