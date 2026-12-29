# Mixture-of-experts quantization

An eight-expert layer uses two experts for each token. Can we budget for just two? For a single token’s arithmetic, often yes. For the weights that must fit in memory, the answer depends on where the other six live.

## Core

### One format for every expert

A router maps a hidden state $x$ to logits $r$. Keep the largest $k$, normalize on that set and set all other gate weights to zero. Write $g_e$ for the resulting coefficient and $f_e$ for expert $e$.

$$y=\sum_{e=1}^L g_e f_e(x),\qquad \sum_e g_e=1.$$

Start by keeping the router in high precision. Quantize each expert matrix independently, using a common bit width, group size and rounding rule. A simple four-bit baseline divides each group by its maximum magnitude over seven, rounds to the nearest integer and clips to $[-7,7]$. Encode all-zero groups separately or use unit scale and zero codes. Measure the error of the **combined** output with the original routing decisions.

Suppose every expert has 100 million weights. One FP16 scale per 64 weights gives $4+16/64=4.25$ bits per weight. All eight experts occupy 425 MB in decimal units before padding. Two selected experts account for 106.25 MB. The model still needs access to every expert that a future token could select.

Shared experts, attention and embeddings have their own costs. Count each shared expert once in resident memory and include its work on every token that uses it. Offloading moves some resident bytes into a transfer budget.

### What a batch actually touches

Let $p_e$ be the chance that a token selects expert $e$. For $B$ independently routed tokens the expected number of distinct selected experts is

$$\mathbb{E}D_B=\sum_e\left(1-(1-p_e)^B\right).$$

The derivation counts the indicator that each expert appears at least once. Experts within a token can be dependent. Independence across tokens is the assumption that gives the power $B$.

With eight experts and uniform top-two routing, four tokens touch about 5.47 experts on average. Sixteen touch about 7.92. A kernel that groups tokens by expert can reuse a matrix across all of its assigned tokens. If that matrix must be fetched once, the relevant cost is its size times the probability that it appears. If the kernel reads tiles repeatedly, the distinct count is only a lower-level description of the work.

Real batches violate independence. A burst of requests in one language may concentrate on a few experts. Measure the histogram of tokens per expert and the number of distinct experts for each actual batch. The same average activation frequency can come from many small groups or a few large ones.

On sharded deployments also record the busiest rank. If a single device receives half the tokens, the other devices may wait for it even when total traffic is low. Changing weight precision does little for a delay dominated by moving hidden states between devices.

## Methods

### MoEQuant and the samples each expert sees

A dense projection sees every token. Expert $e$ sees only tokens assigned to it. For a local weight fit, collect the inputs to the particular matrix inside the expert, which may already have passed through a gate and nonlinearity. For routed positions $I_e$ the unweighted statistic is

$$H_e=|I_e|^{-1}\sum_{j\in I_e}x_jx_j^\top.$$

If no token visits the expert this expression is undefined. A large damping term can make a solver run while hiding that absence. Log the count and choose a fallback, such as weight-only rounding or another calibration pass.

[MoEQuant, Section 4.2](https://arxiv.org/pdf/2505.03804v1#page=5) generates candidate sequences and prunes continuations using both model likelihood and imbalance in expert usage. This changes what reaches the fit. Its [affinity-guided loss, Equation 18](https://arxiv.org/pdf/2505.03804v1#page=6) also weights each term in the local squared error by the gate coefficient. Two tokens sent to the same expert can consequently have very different influence.

Those interventions answer different questions. Balancing can reduce uncertainty about a rarely visited expert. Gate weighting can reduce the influence of examples for which that expert contributes little. Compare each intervention separately. A larger count obtained by repeating a nearly identical sequence need not improve the rank of $H_e$. Inspect how many independent input directions the new examples add.

### When should the gate weight be squared?

Hold the input and router fixed. Write $\delta_e$ for the change in expert $e$’s output. Squaring the change in the mixture gives

$$\|\Delta y\|^2=\sum_e g_e^2\|\delta_e\|^2+2\sum_{e<f}g_eg_f\,\delta_e^\top\delta_f.$$

This is why a linear gate weight in a local loss deserves scrutiny. With a single perturbed expert, the exact squared mixture error uses $g_e^2$. With several perturbed experts there are cross terms. For normalized nonnegative gates, convexity also gives a useful upper bound,

$$\|\Delta y\|^2\leq\sum_e g_e\|\delta_e\|^2.$$

Thus the linear weighting has a defensible interpretation for whole-expert errors even when the cross terms are unknown. Extending that argument to an internal matrix requires accounting for the transformations that follow it.

Take gates $0.75$ and $0.25$ and scalar errors $1$ and $-3$. The mixture error vanishes. Reversing the second sign leaves both local squared errors unchanged and raises the squared mixture error to 2.25. Either sign gives 3 under the linear bound.

A practical check is to accumulate three numbers on held-out routed tokens. Compare the actual squared mixture error, the sum with squared coefficients and the linear bound. The gap between the first two directly measures the aggregate cross term. It may be positive in some layers and negative in others.

### EAQuant and changes of route

The previous argument assumed that the same experts receive each token. Even a high-precision router can change its decision if preceding layers perturb its input. Sort the original logits and let $m=r_{(k)}-r_{(k+1)}$. The selected set is stable whenever

$$m>2\|\Delta r\|_\infty.$$

Every selected logit can fall by at most the perturbation bound. Every unselected logit can rise by the same amount. Failing the inequality merely leaves the outcome uncertain. Exact ties require a specified tie rule.

[EAQuant, Equation 10](https://arxiv.org/pdf/2506.13329v3#page=5) adds a distributional penalty over routing-relevant experts to logit reconstruction. It includes candidates immediately below the cutoff. Its calibration procedure also collects additional samples for underused experts. A smaller mean squared logit error by itself could leave almost every close contest on the wrong side of the cutoff.

To diagnose a changed prediction, replay the compressed experts with reference inputs and original gates. Next supply the perturbed inputs while forcing the original gate weights. Then recompute the gate weights on the original selected set. Finally release the selection. The successive differences separate several effects in one specified order.

Save unrounded logits, selected indices and normalized weights. A log of indices alone misses changes in how much the router relies on each selected expert. Two runs can agree on every index and still produce different mixtures.

### AlphaQ allocates precision without routing data

A common rule protects frequently selected experts. That is risky when yesterday’s prompts differ from tomorrow’s. [AlphaQ, Section 3](https://arxiv.org/pdf/2606.04980v1#page=5) estimates a tail exponent from eigenvalues of a weight correlation matrix. A heavier spectral tail yields a smaller exponent and higher assigned importance in its allocation procedure. The proxy is available before observing a single request.

For an illustrative allocation problem let $C_{e,b}$ be actual bytes at precision $b$ and $D_{e,b}$ a distortion estimate. Select one legal format per expert under a memory limit $M$.

$$\min_{\{b_e\}}\sum_e a_e D_{e,b_e}\qquad \mathrm{subject\ to}\qquad \sum_e C_{e,b_e}\le M.$$

The weights $a_e$ might encode frequency, spectral importance or a combination. A spectral score and a frequency estimate are measuring different properties. An expert could have a distinctive spectrum and receive virtually no traffic in a particular application. Equalize the budget and the candidate formats before comparing scores.

Also enforce per-device limits. A globally feasible allocation can overload one shard. If each precision requires its own grouped matrix multiplication, a mixture of widths can split a useful batch into several tiny launches. Report the surviving groups by shape and width. An allocation that saves memory while increasing decode time may still be valuable when it makes another replica fit.

## Future work

### Which routing changes actually harm the output?

An expert swap can be harmless when the two experts produce almost the same output. A routing penalty that treats every swap alike may spend most of its effort preserving interchangeable choices. The difficulty is that the unselected expert’s output is usually never computed.

On a small development trace, run the first excluded expert as well as the selected set. Construct a second output by replacing the last selected expert and recomputing the normalized weights. The distance between those outputs estimates the consequence of that particular swap. Pair it with the observed margin to separate **likelihood of change** from **cost of change**.

Now compare three router fits at equal precision. Weight all positions equally, emphasize small margins, or emphasize small margins with large replacement costs. Charge the additional expert evaluations to the profiling budget. Give the simpler procedures an equally expensive opportunity to collect more ordinary samples.

Measure the next-layer residual change and final token loss on unseen requests. A reduced swap count with unchanged loss would weaken the case for preserving all decisions. A gain that disappears after allowing upstream inputs to change would expose a different problem. The identity of the closest challenger may be unstable across compressed prefixes.

There is also a direct failure case for the measurement. Two experts with very different output vectors might disagree almost entirely in directions that later layers ignore. Comparing the distance with the loss from a forced swap tests whether the cheap target is trustworthy.

### Should an expert’s precision follow its busiest neighbor?

Consider two equally popular experts on the same device. One usually runs alone while the other is often selected alongside three costly neighbors. Compressing the second could shorten the slowest batch even if both save identical bytes. Alternatively, a new format could split a well-filled kernel and make that batch slower.

Collect a routing trace with timestamps, device assignments and token counts per expert. Replay it twice. Preserve the observed co-occurrences in one replay. In the other, shuffle entire token assignments across batches of the same size, preserving each token’s selected set and overall frequencies. The difference exposes scheduling effects that marginal popularity cannot explain.

Fit an allocation using measured per-shape execution times and a second using only frequency. Require the same resident bytes per rank and the same held-out loss tolerance. Evaluate both on a later trace and report upper-tail step latency along with typical throughput. Retain a uniform-precision baseline because it can combine more work in a single launch.

The replay freezes routing. In a live system, different precision can change both the token stream and the composition of later batches. Run the leading allocations with the scheduler enabled on the same arrival trace. If the order reverses, inspect the first batches where queue membership diverges. A predictor that depends on exact pairings from yesterday’s trace may be less useful than a conservative bound on shard imbalance.
