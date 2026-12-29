## A cache can choose the right scale one page late

Can yesterday's key magnitudes select today's grid? Run `python systems_pilot.py` with NumPy. The experiment changes page order while preserving every key, value and query. A final attention read sees all positions without positional encoding, so reordering cannot change the uncompressed output.

Each of 32 seeds produces 16 pages of 32 Gaussian keys with 16 channels. One half has twice the standard deviation of the other, at fixed expected energy. Eight pages favor each half. Compare like pages together with strict alternation. Values and 64 probe queries are independent standard Gaussians.

Fit two per-channel grids from mean absolute maxima over 64 separate calibration pages scaled to each regime. Use signed three-bit codes and FP16 steps. The fixed grid averages the two step vectors before storage. Adaptive writers spend one selector bit per page. Choose the higher-energy half of the previous page or of the first key on the current page. Both start with the first key.

| Mean squared output error / reference energy | Together | Alternating |
| --- | --- | --- |
| Fixed | 12.82% | 12.82% |
| Previous page | 9.74% | 23.33% |
| First key | 9.24% | 9.24% |
| Known regime | 8.68% | 8.68% |

The previous-page rule beat the fixed grid in 28 of 32 grouped runs and zero alternating runs. Identical regimes erase the difference. A stationary test alone can reward a stale selector. Before fitting a larger model, test reordered streams and charge for both tables. This synthetic final read measures neither decoder feedback nor serving latency.
