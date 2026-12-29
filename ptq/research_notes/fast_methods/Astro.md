# Astro · v1

[arXiv:2602.07596 v1](https://arxiv.org/pdf/2602.07596v1#page=8) · Eq. 10 discussion, Tables 3–4

**Mechanism.** Regularize weight groups according to activation strength while trying to keep the reconstructed unquantized model near its original output. This assumes room for low-cost movement.

**Reported result.** LLaMA-2-7B W3A16 G128 WikiText-2 perplexity with guided versus uniform coefficients is 5.95 versus 6.01 at β=5×10⁻⁵. At β=10⁻⁴ uniform slightly wins, 6.04 versus 6.05. At 5×10⁻⁴ both exceed 34.

**Test to run.** Tune each strength independently on validation data. Compare guidance with shuffled coefficients. A tie would challenge the need for activation-specific assignment.

**Unchecked.** Tuning variance, theorem assumptions across checkpoints and independent execution.
