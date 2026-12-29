# A controlled test of calibration length and document weighting

**With the same 1,600 token vectors, equal document weighting lowers domain A’s loss when all A documents are short and raises it when all are long.** This simulation assigns lengths after the activation vectors have been generated. It therefore isolates a weighting effect that can exist without position embeddings, attention or natural language.

![Two synthetic experiments measuring reconstruction error as domain weight and token count change](weighting.png)

## 1. Keep all token vectors fixed

The [first pilot](README.md) changed the relative weight of two domains by changing the normalization of each sequence. To test whether the domain assignment matters, use the same 320 vectors from A and 1,280 vectors from B in each of three arrangements below. In all cases there are 20 short sequences of length 16 and 20 long sequences of length 64. Each row compares a GPTQ fit giving equal weight to documents against one giving equal weight to tokens. Domain A always has 20% of token mass.

| A allocation | A share of documents | Relative change in A loss | Relative change in B loss | Change in balanced loss |
|---|---:|---:|---:|---:|
| 20 short | 50% | −10.78% | +10.07% | −1.52% |
| 4 short and 4 long | 20% | +3.33% | +2.61% | +2.99% |
| 5 long | 12.5% | +11.71% | −0.38% | +6.31% |

All three token-weighted Gram matrices must agree within 1e−12. The document-weighted estimates assign each short token four times the weight of a long token. The middle row keeps each domain’s total mass fixed while changing the weights of individual samples within it. Its mean balanced penalty is +2.99% (paired bootstrap interval +2.61% to +3.36%). Domain B’s −0.38% change in the last row is poorly resolved (−1.13% to +0.38%).

The negative control draws both domains from the same covariance. Across those three arrangements the balanced penalty is +2.82% to +2.89%. Assigning extra weight to a domain looks useful here only when the populations differ and the evaluation mixture values that change. No conclusion about actual language-model sequence lengths follows without measuring real activations.

[All 832 partition comparisons](partitions.csv) · [Six summaries](partition_summary.csv) · [Code](partition_control.py)

## 2. Is this just fewer effective samples?

Conditional on each seed’s fixed Gaussian loadings, the tokens in this control are independent and identically distributed. Write one token’s contribution to a single Gram matrix entry as Z. A weighted sum with weights summing to one has variance Var(Z) × Σwᵢ². A uniform sample of N effective positions matches that variance when N = 1 / Σwᵢ².

With 20% short tokens assigned half the weight, the effective fraction is 1 / (0.5² / 0.2 + 0.5² / 0.8) = 0.64. For 1,600 input tokens this gives 1,024. This calculation concerns the variance of a linear statistic. The inverse, damping and rounding steps that follow are nonlinear.

The [second control](sample_size.py) tests a single synthetic population at four budgets. It compares all tokens with equal weight, all tokens with the 50/50 weighting above, and a uniformly weighted random subset with 64% of the tokens. All methods use W3G32 and identical evaluation vectors within each seed.

| Tokens | Variance-matched subset | Reweighted vs all | Subset vs all | Reweighted vs subset, paired 95% interval |
|---:|---:|---:|---:|---:|
| 800 | 512 | +4.13% | +9.92% | −5.97% to −4.55% |
| 1,600 | 1,024 | +2.95% | +4.34% | −1.89% to −0.81% |
| 3,200 | 2,048 | +1.79% | +2.27% | −0.94% to +0.02% |
| 6,400 | 4,096 | +0.87% | +1.30% | −0.95% to +0.12% |

The penalty shrinks with more samples for this weighting. At 800 and 1,600 tokens the equal-variance subset is distinctly worse, so the variance calculation does not predict interchangeable quantizer behavior. The 35% short-weight arm is also in the [full summary](sample_size_summary.csv). Its effect is smaller and does not decline monotonically. All reported changes are means of paired relative changes, so differences between columns need not reproduce paired ratios.

## Design limits and next test

The independent token model omits autocorrelation, padding, changes in activations caused by real positions, and nonlinear downstream behavior. These are exploratory follow-ups motivated by the first simulation. Each uses 32 new paired seeds. The mixed assignment averages 11 random splits within each seed. Bootstrap resampling uses 10,000 draws of seeds, preserving pairing. There is no correction for multiple comparisons.

A real test would cache per-document Gram matrices from the same forward passes, then vary token, document and intermediate weights without rerunning attention. Repeat with real short and long contexts, balanced within topic. If the apparent length benefit survives both fixed-activation reweighting and a fresh matched-topic forward pass, compare its sign with the actual deployment mixture. Include packed-model checksums to identify backend drift.

## Reproduce

From the workspace root, use Python and NumPy for both tests. The last command additionally uses Matplotlib to refresh the illustration.

```powershell
python -B ptq/research_opportunities/pilot/partition_control.py
python -B ptq/research_opportunities/pilot/sample_size.py
python -B ptq/research_opportunities/pilot/plot_effects.py
```

[All 384 sample-size comparisons](sample_sizes.csv) · [Original assumptions and source links](README.md) · [Independent arithmetic check of the first pilot](../../research_notes/check_pilot.py)
