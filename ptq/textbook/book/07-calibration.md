# Calibration data

Two engineers use the same text, tokenizer and quantizer. One averages a loss over tokens. The other averages the mean loss of each request. If a long request contains mostly code and short requests contain mostly prose, the engineers have asked the quantizer to preserve different things.

## Core

### Random windows and their implicit objective

The simplest calibration set is a random sample of fixed-length windows. Run the original model in evaluation mode. At a linear layer save the input $x_j$ to the multiplication, after any preceding normalization. The index $j$ denotes one retained token position. With $n$ positions, a common local objective for the reconstructed weight matrix $U$ is

$$J(U)=\frac1n\sum_j\|(W-U)x_j\|_2^2.$$

Sampling starts uniformly over all valid starts gives long documents more chances to contribute. Sampling a document first and then a start within it gives short documents more influence. A new start also removes earlier context. Moving a boundary can change the activation of a token even when its ID stays fixed.

Keep document identifiers, offsets, position IDs, masks and tokenizer revision with the sample. Decide whether an example may cross document boundaries. Draw development and final evaluation documents before making overlapping windows. Two nearby windows from one passage can share almost every target token.

A reasonable first comparison is three independent calibration draws at a fixed token count. Evaluate every resulting model on the same examples. The spread tells you how large an apparent improvement a different draw alone could plausibly produce. Three draws are a diagnostic, too few for a precise estimate of the tails.

### Streaming the statistic that the layer needs

Let $r_j$ be a nonnegative weight attached to each valid position, with total mass $R>0$. For quadratic reconstruction collect the uncentered second moment

$$H=R^{-1}\sum_j r_jx_jx_j^\top,\qquad J_r(U)=\mathrm{tr}((W-U)H(W-U)^\top).$$

For a PyTorch layer with input shaped batch by length by feature, accumulate a numerator and a mass. Pass the original two-dimensional validity mask, aligned to those positions. An attention bias matrix used inside the model has a different meaning.

```python
def accumulate(S, mass, x, valid, weight):
    keep = valid.bool()
    rows = x.detach()[keep].double()
    r = weight[keep].double()
    rows = rows * r.sqrt().unsqueeze(1)
    S.addmm_(rows.T, rows)
    mass.add_(r.sum())
```

Initialize both accumulators to zero in float64 on the input device. Divide once after the last batch. With $r_j=1$ each token contributes equally. With $r_j=1/n_d$ for the $n_d$ retained positions of document $d$, documents contribute equally. Use the **square root** when scaling rows. The weight enters the product twice.

At width 8192 a dense double-precision statistic occupies 512 MiB. Accumulate one layer at a time, or share a statistic among projections that receive exactly the same inputs. A per-channel clipping procedure may need just the diagonal or a histogram. A full second moment cannot recover a maximum.

## Methods

### Self-calibration replaces the text source

The original training corpus may be unavailable. [Williams, Chrysostomou and Aletras](https://arxiv.org/pdf/2410.17170v2#page=3) generate sequences from the model itself, beginning with the start-of-sequence token. The generation temperature changes which parts of the model distribution are sampled. The resulting sequences can enter the same calibration routine as web text.

Suppose an assistant is used primarily for editing code. Unconditional sampling might produce little code, while a library of editing prompts might produce too much boilerplate. Repetition matters. A thousand different requests can begin with the same system message. If those positions are retained each time, a small set of nearly identical activations receives a large fraction of the fit.

A useful comparison includes generic text, unconditional generations and generations conditioned on example requests. Match the number of nonpadding positions and the context-length distribution. For conditioned text, report separate totals for prompt and continuation tokens. A model that improves because it sees the deployment template has learned something useful, but the result says little about unconditional generation.

Save the token sequences before fitting. If every candidate quantizer generates its own calibration text, the study changes both what the candidate sees and what it does with the data. Generating once from a common high-precision model removes that feedback. Allowing feedback deliberately leads to a separate question about performance on the model’s own trajectories.

### CoverCal selects rare activation events

A single unseen channel excursion can cause severe saturation under a fixed activation range. [CoverCal](https://arxiv.org/pdf/2604.24008v1#page=1) treats the choice of examples as weighted coverage of outlier channels. Suppose a profiling pass gives example $j$ a set $A_j$ of layer and channel pairs whose activations exceed chosen thresholds. Give each pair $i$ weight $v_i\ge 0$.

$$F(S)=\sum_{i\in\cup_{j\in S}A_j}v_i.$$

At each step choose the example with the largest new covered weight. If three equal-cost examples cover $\{a,b\}$, $\{a,c\}$ and $\{d\}$ with weights $(5,2,1,4)$, the greedy rule first chooses the first example, worth 7. The second now adds only 1. The third adds 4 and wins the next slot.

This rewards novelty. Once a channel is covered, observing a second extreme contributes nothing to that channel’s score. Range estimation might benefit from seeing the first event. Estimating a stable second moment or a tail probability could require dozens. Check which of these statistics the quantizer actually uses.

Equal example counts also conceal differences in cost. With variable lengths, record tokens processed in the profiling pool as well as tokens retained. A selection routine that runs on the CPU can still depend on an expensive earlier forward pass. Compare against random selection allowed to spend that extra compute on more fitting examples.

### FragCal-DC targets losses in particular capabilities

[FragCal-DC](https://arxiv.org/pdf/2611.11079v1#page=1) starts with a low-bit scan to find task families where a model retains little of its original accuracy. It mixes training examples from those families into a generic calibration corpus. The target has changed again. Seeing the most unusual activation is useful here only to the extent that it helps preserve the task.

A close reading of [Table 11](https://arxiv.org/pdf/2611.11079v1#page=15) shows why the comparison matters. At two bits, the SignRound V2 contrast with the generic baseline is positive on all six models. The mean increase from the printed values is about 1.83 percentage points. Dropping any one model leaves a mean between 1.60 and 2.10 points.

One might infer that iterative quantizers benefit more from curated examples than single-pass methods. That claim calls for a different comparison. At three bits, using the same generic reference and subtracting the mean response of the single-pass pair from that of the iterative pair gives about 0.06 points over the six models. The [panel recalculation](../../research_opportunities/fragcal/README.md) reports both contrasts.

The two observations can coexist. A quantizer can be responsive at its lowest usable precision and insensitive one bit higher. Some models informed the original family selection. A stronger transfer test would freeze those families and evaluate the mixture on unseen model families, with independent training and evaluation items and a generic control matched for formatting.

### What changes when only the weights of examples change?

A [controlled simulation](../../research_opportunities/pilot/cached_fits.md) keeps 65,536 saved input vectors from each of two synthetic populations. Population A forms 32 windows of 2,048 positions. B forms 128 windows of 512 positions. Equal window weights give B four times the mass of A. Equal token weights give each half.

A three-bit GPTQ fit uses the same original weights, grids, vector order and group size of 32 in both cases. The first layer and first draw give these [held-out relative squared errors](../../research_opportunities/pilot/cached_demo.csv). Each population’s denominator is its original squared output norm.

| Fit | A | B |
| --- | --- | --- |
| Equal tokens | 0.01135943 | 0.01126539 |
| Equal windows | 0.01394776 | 0.01017858 |

Give A a fraction $q$ of the final score and B the rest. The excess error of equal windows is

$$0.00258833q-0.00108681(1-q).$$

The ranking changes at $q\approx0.296$. An even mixture prefers equal tokens. At $q=0.25$, equal windows win. The winner depends on how one values the two populations even after both models have been fitted.

These are simulated linear layers. The control establishes a mechanism for a reversal without token changes. To estimate its importance in a transformer, cache actual layer inputs once, vary only their weights, export both candidates and evaluate intact models. Changing window boundaries during this test would reintroduce a change in context.

## Future work

### How much benefit comes from the prompt template?

A calibration mixture improves multiple-choice accuracy. Its examples share three things with the evaluation set. They discuss similar topics, use the same answer labels and put the answer at the end of a familiar prompt. The mixture could help because it preserves the network’s response to the task or simply because it preserves the last few token positions where scores are read.

Construct four calibration sets by crossing subject matter with format. Take disjoint passages from the target subject and an unrelated subject. Express each as plain text and as a question with choices. Match length, answer-position frequencies and repeated template tokens as far as possible. Keep a separate evaluation panel with new content in both the familiar format and an independently written one.

Record answer logit margins for each prompt and their changes after quantization. Split them by original margin. A tiny restoration near zero can flip accuracy without materially changing a large-margin prediction. Measure change in the full answer distribution too. If format alone drives the gain, unrelated material in the familiar template should recover much of it, with poorer transfer to the rewritten template.

An interaction would be more interesting. Related material might help only when the answer position receives substantial weight. Repeat the fit while changing just the contribution of those positions to the loss. Keep the forward pass intact so that the last position can still attend to the passage. That intervention separates exposure to the text from the cost assigned to an error at its end.

### Which statistics justify collecting another batch?

Rare channels suggest collecting more examples. Strong correlation between neighboring tokens suggests collecting different examples. Neither observation tells an engineer when the next batch is unlikely to change the quantizer’s decision.

For each layer, retain a small set of candidate grids or clipping limits. Estimate their pairwise loss differences on successive independent documents. When two candidates repeatedly trade places, ask whether those switches cost anything. If both are nearly tied, stabilizing the winning label may waste the entire profiling budget.

Consider a stopping policy based on the excess loss of the current choice against alternatives on fresh documents. Compare it with fixed token counts, a threshold on newly covered channels and stability of the leading eigenspace of $H$. Give all policies the same candidate generator. Charge the fresh documents and the time spent rescoring candidates to each policy.

Repeatedly looking at a noisy difference and stopping at the first favorable estimate makes that estimate optimistic. Freeze each stopping rule on development streams. On new streams, let it stop, then measure regret against a large-sample fit on another untouched panel. A policy that appears stable on generic prose may stop before seeing any code. Report regret by domain and the fraction of runs that saw no examples from a domain at all.

The result would be especially useful if different statistics predict different failures. Coverage might tell us when clipping is safe while candidate agreement tells us when further rounding optimization is unlikely to pay.
