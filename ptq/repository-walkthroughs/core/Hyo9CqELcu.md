# Owen-MoE and coalition-aware bit allocation

[Manuscript](https://openreview.net/pdf?id=Hyo9CqELcu) · [Core papers](README.md)

## Define which intervention is measured

**Manuscript only.** The [submission, p. 1](https://openreview.net/pdf?id=Hyo9CqELcu#page=1) states that the complete code will be released upon acceptance. A matching implementation could not be verified. The following trace distinguishes the method from the generic weight quantizer to which it delegates the final bit map.

[Section 2, Eqs. 1–2, pp. 2–3](https://openreview.net/pdf?id=Hyo9CqELcu#page=3) targets a static assignment of bit widths to experts. Even at fixed routing, a squared output error can contain terms involving two expert perturbations. A per-expert score that drops all cross terms can misprice a pair. The proposed proxy measures the loss effect of *availability* before any candidate mixed-precision map is quantized.

For a set of available experts $S$, the paper suppresses the other routing logits by a large negative bias and zeroes their outputs. It selects up to $\min(k,|S|)$ available experts and renormalizes their gate weights. The empty set leaves the residual path. Define the value as $v(S)=\ell(\varnothing)-\ell(S)$ for calibration language-model loss $\ell$. In particular $v(\varnothing)=0$. Restoring a member changes the alternatives available to the router. Its marginal contribution need not equal the error produced by rounding just its weights.

## Restrict the order of entry

[Section 3.1, pp. 3–4](https://openreview.net/pdf?id=Hyo9CqELcu#page=3) averages expert output vectors over tokens and calibration examples. Complete-linkage agglomeration uses one minus cosine similarity of these signatures. The tree is cut to five coalitions per layer. The Qwen3 protocol places experts receiving no calibration tokens in a separate coalition and clusters the rest into four when necessary. Lack of traffic under the original router does not preclude traffic under a restricted availability set.

[Sections 3.2–3.3, p. 4](https://openreview.net/pdf?id=Hyo9CqELcu#page=4) sample a coalition permutation and a permutation within each coalition. Concatenation gives an expert sequence with contiguous coalitions. For one trial, evaluate successive prefixes on the same calibration batch. Credit the difference $v(P\cup\{i\})-v(P)$ to expert $i$ when it enters after prefix $P$. Then average the signed changes per expert across trials. The prefix differences telescope to the entire trial's value, giving a useful check on batching and sign conventions.

As an independent example, let the coalitions be $\{a,b\}$ and $\{c\}$ and let the only reward be one when all three are present. The last entrant receives all the credit. Expert $c$ is last in half the coalition orders, and $a,b$ split the other half. The resulting values are $1/4,1/4,1/2$. Unrestricted shuffling would give each $1/3$.

## Turn the signs into a static map

[Section 3.4, Eq. 7, p. 5](https://openreview.net/pdf?id=Hyo9CqELcu#page=5) defines capacity by the absolute value of the **signed sum** in a coalition. Sort ascending with ties settled by coalition index. The first $\lfloor\alpha m\rfloor$ coalitions are eligible for compression. Experts in all other coalitions receive four bits.

Inside an eligible coalition of size greater than one, protect expert $i$ at four bits when its absolute credit divided by capacity exceeds $\tau$. A zero denominator gives ratio zero. Eligible singletons receive two bits. So do unprotected members. Credits of 0.6 and −0.5 give capacity 0.1 and ratios 6 and 5. Changing the second credit to −0.6 invokes the zero-capacity convention instead. The ratio is neither a probability nor a normalized distribution over members.

## Reconcile the assignment with the memory budget

Section 3.5 counts $\sum_i b_i|W_i|/8$ bytes for expert weights. Holding the threshold fixed gives a staircase in $\alpha$. An arbitrary requested average can fall between attainable points. The matched controls preserve each layer's realized four-bit count. Equal counts imply equal payload for equal-sized experts, while unequal sizes require the explicit weighted sum.

The [main experimental protocol, p. 6](https://openreview.net/pdf?id=Hyo9CqELcu#page=6) specifies 16 trials for Qwen3 and 32 for Mixtral and applies asymmetric AutoRound in groups of 128 for 200 iterations on 128 WikiText samples of length 512. Those settings describe the final quantization stage. They do not supply the preceding masking, coalition construction, tie handling or prefix reuse code. Those implementation details remain open.
