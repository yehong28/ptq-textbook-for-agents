# Mixed precision and sparse exceptions

A model fits with six MiB to spare. You can spend the space on an extra bit in a few projections, or keep selected weights in high precision. The difficult part is knowing which errors that purchase will actually remove.

## Core

### Measure a change from a specified baseline

Start with one supported low-bit format everywhere it is legal. Include the embeddings, output head, metadata and any unquantized layers in the resident total. Reserve space for runtime state before setting the weight budget.

For each tensor $i$ and candidate format $q$, record the change in resident bytes $b_{iq}$ and the gain $g_{iq}$ on validation data. If lower loss is better, use

$$g_{iq}=L(\mathrm{base})-L(\mathrm{base\ with\ one\ replacement}).$$

Use the same examples in both evaluations. Include the option to keep the current representation at zero extra cost and zero gain. With one choice $q_i$ per tensor and $B$ spare bytes, the simplest allocation model is

$$\max\sum_i g_{i q_i}\qquad\mathrm{subject\ to}\qquad\sum_i b_{i q_i}\leq B.$$

Suppose each upgrade adds one bit per weight with unchanged metadata. A contains $16\times 2^{20}$ weights. B and C each contain $24\times 2^{20}$. Count additional correct answers on the same hundred questions.

| Upgrade | Extra MiB | Gain | Gain per MiB |
| --- | ---: | ---: | ---: |
| A | 2 | 5 | 2.50 |
| B | 3 | 7 | 2.33 |
| C | 3 | 6 | 2.00 |

Buying by gain per MiB selects A and B for a predicted gain of 12. The remaining MiB buys nothing. B and C together promise 13.

### Solve the discrete problem

This is a multiple-choice knapsack problem. For each exact cost, keep the best score achievable after processing a prefix of the tensors. Use a fresh dictionary for each tensor so two alternatives for the same tensor cannot both enter the solution.

```python
def allocate(menus, budget):
    states = {0: (0, ())}
    for menu in menus:
        new = {}
        for used, (gain, path) in states.items():
            for name, cost, delta in menu:
                total = used + cost
                if total > budget:
                    continue
                score = gain + delta
                if total not in new or score > new[total][0]:
                    new[total] = score, path + (name,)
        states = new
    best = max(states, key=lambda t: (states[t][0], -t))
    return best, states[best]
```

Use nonnegative integer costs and include the baseline in every menu. With costs in MiB, the three menus contain the common option `("keep", 0, 0)` paired respectively with `("A", 2, 5)`, `("B", 3, 7)` and `("C", 3, 6)`. At budget 6 the result is `(6, (13, ("keep", "B", "C")))`.

For large problems, sort states by ascending cost after each menu and keep only strict improvements in score. A cheaper state with an equal or higher score can afford every continuation that the expensive one can. If rounding to larger memory units, round each cost up and the budget down. This preserves feasibility at the price of potentially discarding good solutions.

### The exact solver can pick the wrong model

The baseline gets 80 questions right. For this constructed example every upgrade preserves those answers. A question is recovered if any one of its listed upgrades is active.

| Upgrades able to recover the question | Count |
| --- | ---: |
| A alone can help | 3 |
| B alone can help | 1 |
| C alone can help | 2 |
| Either A or B | 2 |
| Either B or C | 4 |
| None | 8 |

The individual gains are exactly 5, 7 and 6. But B and C recover four of the same questions. They give 89 correct answers. A and B give 90. A and C give **91** while using just five MiB.

The solver handled the byte constraint exactly. Its objective charged twice for a recovered answer. To diagnose this, measure a pair’s interaction using gains from the same baseline.

$$I_{ij}=g_{ij}-g_i-g_j.$$

Here $I_{BC}=-4$. In a real model, two changes can also work only together or spoil previously correct answers. Keep item-level predictions and evaluate actual pairs. The union of two lists of corrected answers cannot generally predict the joint result.

When full pair testing is too costly, start with the proposed winner and its closest feasible exchanges. Re-evaluate gains around the new baseline after a large move. Hold out an independent test set until the candidate list is fixed.

## Methods

### OWQ and protected columns

A full bit on a projection can be an expensive way to fix a handful of input features. OWQ allows a few columns to remain in high precision while the rest use a low-bit representation.

Let $W$ have $m$ rows, let $X$ contain $n$ input tokens in columns and set $H=XX^\top/n$. Form a trial reconstruction $U$. The squared output error caused by replacing just column $j$, averaged over tokens and summed over outputs, is

$$S_j=H_{jj}\|W_{:,j}-U_{:,j}\|_2^2.$$

The product matters. A feature with a large second moment but exactly representable weights scores zero. In [OWQ, p. 4, Eq. 6](https://arxiv.org/pdf/2306.02272v4#page=4) this score ranks columns up to the normalization of the Hessian. The [trial quantizer, lines 125–135](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/main.py#L125-L135) can omit the error multiplier. Check the setting before comparing masks.

The [ordering step, lines 60–82](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/owq/recon.py#L60-L82) moves selected columns to the end, leaving them available to absorb corrections. Save the resulting precise values and their original column indices. Copying those columns from the initial checkpoint can undo part of the compensation.

Create several legal protected counts and measure the gain of each **complete** reconstruction. The [budget conversion, lines 70–86](https://github.com/xvyaward/owq/blob/03cfc9941cfbe951ca7dbc614c66bc625fbb9857/main.py#L70-L86) rounds odd counts upward to an even number. Recompute bytes from the chosen counts. A nominal average precision may lie between two feasible layouts.

### SpQR and individual exceptions

If one entry in each of many columns dominates the loss, a precise column path spends most of its bytes on harmless weights. SpQR can protect individual entries. It also compresses the group scales and zero points, which become expensive as groups shrink.

During sequential rounding let $r$ be the current weight minus its candidate. Let $T$ be the upper Cholesky factor satisfying $T^\top T=(H+\lambda I)^{-1}$ in processing order. The score used to flag an expensive decision is

$$\left(\frac{r}{T_{jj}}\right)^2.$$

This accounts for the freedom of later columns to compensate. The score’s units depend on how the input moment and damping are scaled. A fixed threshold copied between implementations can produce very different exception densities.

There are two selection steps. The [range-fitting path, lines 149–170](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L149-L170) tries leaving weights out to detect likely outliers, then substitutes the remaining mean for suspected entries while fitting the grid. The [final gate, lines 204–244](https://github.com/Vahe1994/SpQR/blob/543d10e56f921e5eeb10d5f0aaaccd30b6662d0e/spqr_engine.py#L204-L244) tests actual rounding errors after previous corrections and retains the current precise value where necessary.

Log both masks. An entry excluded from the fit can land near the resulting grid. Conversely, a previously ordinary entry may have moved after compensation. Only the final stored mask determines the sparse payload.

See [SpQR, pp. 6–7, Algorithm 1](https://arxiv.org/pdf/2306.03078v1#page=7). Sweep thresholds and price each resulting artifact. Assuming an exact number of saved entries from the initial mask makes the memory constraint unreliable.

### Price the correction path

Take a $1{,}024\times4{,}096$ projection. Retain a dense four-bit array in both layouts and give it the same metadata budget. Store an exact zero at every protected location. Add its precise contribution separately. These are illustrative layouts.

**Scattered entries.** Store 32,768 FP16 values and one two-byte column index for each, grouped by output row. A four-byte pointer for each row boundary adds 4,100 bytes. The total increment is 135,172 bytes, about 0.258 bits per original weight.

**Whole columns.** Store 64 complete FP16 columns with one two-byte index per column. The increment is 131,200 bytes. For slightly less space this layout protects twice as many entries. Its advantage depends on how many important errors occur in those columns.

The sparse path needs a row reduction with indexed input reads. A column path can gather selected inputs and run a smaller dense product. Include the gather, synchronization and final accumulation when timing it. If a grid lacks an exact zero, store a correction equal to the desired value minus the dense reconstruction. Verify its representability in the side array’s dtype.

A practical test is to multiply by selected coordinate vectors. Input $x=e_j$ returns precisely the reconstructed column $j$. Check a protected position, a neighbor in the same group and the first column of a new packed word. This catches double counting and index shifts that dense random probes can obscure.

### Q-Palette and the cost of scoring alternatives

The menu can also contain scalar and vector encodings, different group sizes and different code widths. Testing every replacement through the whole model becomes expensive. [Q-Palette, p. 3, Eq. 1](https://arxiv.org/pdf/2509.20214v2#page=3) separates a layer’s sensitivity from the distortion of each candidate format.

A simple model predicts loss increase from relative squared weight error.

$$\widehat{\Delta L}_{iq}=a_i\frac{\|W_i-U_{iq}\|_F^2}{\|W_i\|_F^2}.$$

Estimate $a_i$ by perturbing just layer $i$ with noise of known relative norm $t$. Regress the measured loss change on $t^2$. For a gain relative to a quantized baseline, subtract the candidate’s predicted loss from the baseline’s predicted loss. Use a separate rule for an all-zero matrix.

[Appendix E.1, pp. 21–22](https://arxiv.org/pdf/2509.20214v2#page=21) describes a data-free variant with 128K generated tokens and 16 KL-divergence evaluations per layer. A direct alternative measures perplexity changes on 256K RedPajama tokens by swapping one candidate into an otherwise quantized model. These protocols also differ in data and loss. Their difference cannot isolate the quality of the linear approximation alone.

The main assumption worth checking is directional. Two formats can give equal error norms while one concentrates error along an important feature. Compare predicted and measured gains for candidates near the winning allocation. A small error far from the budget boundary may be harmless. Reversing a close pair can change the exported model.

## Future work

### Which interactions deserve a second evaluation?

Measuring every possible pair of upgrades quickly dominates the cost of the search. Can a small number of pair evaluations reliably prevent the overlap failure in the hundred-question example?

One hypothesis is architectural. Upgrades that touch a common residual branch may have unusually large interactions. Another is statistical. Two distant upgrades can affect the same examples because both matter when the model is uncertain. Their individual changes in token loss could reveal that dependence before a joint forward pass.

Build a fixed menu of complete artifacts. Use [Q-Palette’s single-replacement protocol](https://arxiv.org/pdf/2509.20214v2#page=22) with mean token loss as the common metric, saving loss changes by document. On small subproblems enumerate all feasible pairs and triples. Reserve the joint measurements for evaluating the search strategies.

Give each strategy the same pair budget. Prioritize architectural neighbors, highly correlated document effects, a random sample, or pairs whose joint cost puts them close to the leading allocation. Fit pair corrections to the additive objective using only purchased measurements. For these small problems, score every feasible triple under that corrected objective.

Compare the validation winner with the best measured feasible triple on a fresh split. Report the loss gap and its variability across document samples. If pair corrections predict pairs accurately but fail on triples, measure the remaining three-way term before investing in a better pair selector. If correlations work only on the selection split, test whether a few long documents control the ranking.

### Is the shape of the error worth modeling?

The noise surrogate asks one coefficient to describe a layer across many formats. A cheaper alternative to exhaustive swaps might need only two coefficients. The question is which extra measurement contains information that a weight norm misses.

Choose candidates with nearly identical relative weight error but different structure. Include a column-protected format, an entrywise exception path and ordinary dense rounding. Match their total resident costs as closely as the layouts allow. For each layer measure the local output distortion $\|(W-U)X\|_F^2/n$ on the same token sample.

Fit the original norm model and a second model with both weight and output distortion. Compare these with a control that spends the same extra computation on more independent noise directions. To isolate the source of the gain, keep document selection, baseline precision and loss function identical across protocols. Reserve an entire format family and a new set of documents for evaluation.

A held-out improvement would support the idea that anisotropic input statistics explain systematic pricing errors. If local output distortion helps only on the formats used for fitting, test a downstream-weighted metric such as [GuidedQuant, p. 5, Eq. 7](https://arxiv.org/pdf/2505.07004v4#page=5). Charge the backward pass to that comparison.

Evaluate the resulting allocations after packing. A better predictor can lose its apparent advantage if it steers the solver toward many small, separately aligned side arrays. Measure the memory gap before interpreting a loss difference as evidence about sensitivity.
