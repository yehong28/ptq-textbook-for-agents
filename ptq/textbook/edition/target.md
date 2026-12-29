# Which output should a layer copy?

The middle layer of a network gives 2. The original model gave 2.6. We can change a single weight and get 3, which is closer.

There’s one layer left. Would you make the change?

## One multiplication at a time

Our whole network consists of three multiplications. Feed in 1. Multiply by 1.3, then by 2, then by 20/13. The fraction looks awkward, but watch what it does to 2.6.

> 1 × 1.3 × 2 × 20/13 = 4

Give each weight two bits. The allowed values are 0, 1, 2 and 3. The first weight rounds to 1. That’s where the trouble starts.

| After | Original | Keep the 2 | Change to 3 |
| --- | ---: | ---: | ---: |
| First layer | 1.3 | 1 | 1 |
| Middle layer | 2.6 | 2 | 3 |
| Last layer | 4 | ? | ? |

The middle weight was already a perfectly good integer. We’re considering changing it because the layer now receives a smaller input. By raising the weight we can make up some of what we lost.

You get to pick the last weight separately for each column. Try all four legal values. Which column lets you finish at 4?

## The answers still within reach

Here are all eight ways to finish. Each entry is the number that comes out of the last layer.

| Middle output | Last weight 0 | 1 | 2 | 3 |
| --- | ---: | ---: | ---: | ---: |
| 2 | 0 | 2 | **4** | 6 |
| 3 | 0 | **3** | 6 | 9 |

Keeping the 2 lets us hit the target exactly. Changing to 3 leaves us with a choice among multiples of three. The best we can do is stay at 3.

![The first route can hit 4. On the second, the target lies between 3 and 6.](reach.svg)

Where did the original error go? Look at the final weight. Its original value was about 1.54. Increasing it to 2 is just what we need to make up for the small input. The middle layer had left us room for a useful error in the last one.

Suppose we could pick any real number for that final weight. An input of 2 would call for 2. An input of 3 would call for 4/3. Both paths could reach the target. The restriction on the *next* layer is what made a better middle answer dangerous.

In Chapter 4 we could judge a rounding decision by looking at the weights still free in the same row. Here our decision also changes what a later layer will receive. Before we try to look that far ahead, we need to settle what it means to get one layer right.

## Two runs of the same example

Run the same sentence through two copies of a language model. Pause them at the same layer, at the same token. One copy has all its original weights. The other has already compressed the layers leading up to this point.

Call the input in the original run *x*. Call the input that really arrives in the compressed run *r*. Let *w* be the original row and *a* a proposed replacement. Which two outputs should we compare?

| Question | Reference | Candidate |
| --- | ---: | ---: |
| How well did we copy the original map on x? | wx | ax |
| How well did we copy it on r? | wr | ar |
| How closely do the two runs agree here? | wx | ar |

Try all three at the middle of our tiny network. We have *w* = 2, *x* = 1.3 and *r* = 1. The first two comparisons give zero error if we keep the 2. The third wants *a* as close to 2.6 as possible, so it picks 3.

We call the third comparison **asymmetric reconstruction**. Each side gets its own input. To see the bargain we’re offering the compressed layer, add and subtract *wr*.

> wx − ar = w(x − r) + (w − a)r

The first term is the error we inherited. The second is what we add by changing the row. For *a* = 3 the two terms are +0.6 and −1. Their sum is −0.4. Squaring each term separately would hide the cancellation.

## How much of the damage can we repair?

Imagine that two tokens reach the layer. Their original inputs were 1.3 and 0.7. Earlier rounding has turned both into 1. With the original weight of 2 we want outputs of 2.6 and 1.4.

We can give the layer any real weight we like. Can we recover both answers?

The layer must give the same answer twice. The best it can do is split the difference at 2. An error of 0.6 remains on each token. Even a much more expensive search for a weight would run into the same problem. The input has lost the distinction the layer needs.

There’s a way to measure this limit on any sample. Keep one input number per token and write *y* for that token’s original output. Fit a real weight *t* to predict *y* from the arriving number *r*. Chapter 4 gave us the rule.

> t = (sum of r × y) / (sum of r²)

Each sum runs over the tokens. We need at least one nonzero *r*. At this fit, the remaining miss *d* = *y* − *tr* has zero average product with *r*. Try replacing *t* with a legal weight *a* and expand the square.

> mean[(y − ar)²] = mean[d²] + (t − a)² mean[r²]

The first term is the price of using this input and a single multiplier. The second is the extra price of our choice of weight. In the example, those prices are 0.36 and zero.

## A mistake that passes a shape check

You saved two columns of numbers yesterday. One holds the arriving inputs. The other holds the outputs you want to recover. Each column has two entries. The layer accepts both files without complaint.

| Token | Arriving r | Wanted y | Product |
| --- | ---: | ---: | ---: |
| First | 1 | 2 | 2 |
| Second | 2 | 3 | 6 |

The best real multiplier is (2 + 6) / (1 + 4) = 1.6. The nearest legal value is 2.

Now suppose you sorted the inputs by sentence length before saving them. The reference outputs stayed in their original order. The first input is now 2 and the second is 1. All four numbers look as familiar as ever.

> New fit = (2 × 2 + 1 × 3) / (4 + 1) = 1.4

The stored weight changes to 1. On the correctly paired tokens, the mean squared error rises from 0.5 to 1. Every average you could compute from either file alone stayed the same.

Keep a sentence identifier and a position with every saved vector. Check which positions were padding. Pick a few tokens and run them again through both models before trusting the files.

### Reading note

The same product of paired measurements appears in [Quantization Error Propagation, p. 5, Eqs. 3–5](https://arxiv.org/pdf/2504.09629v3#page=5). Arai and colleagues give the matrix version of the real-valued fit, then fit a quantized layer to the corrected weights.

## Where should the block end?

Return to our three multiplications. We know how to give the middle layer the closest possible output. We also know exactly what that will cost us one layer later.

Let’s give the middle and last layers a joint assignment. Take the 1 that comes out of the compressed first layer. Try a pair of weights. Score only the answer at the far end of the pair, against the original 4.

We’ve made a **block**. The two layers inside it may have quite different intermediate answers from the original. We judge them together by what they pass to the next part of the network.

Four choices at each layer give sixteen pairs. How many give an exact 4? Its positive integer factorizations are 1 × 4, 2 × 2 and 4 × 1. Our grid rules out the first and last. The pair (2, 2) wins outright.

Notice the change in what we had to save. We need the actual input at the entrance to the block and the original target at its exit. The old 2.6 in the middle is free to change. Every time we try a new middle weight we must run the last layer on the new middle answer.

Making the block longer lets more errors cancel. It also makes a single trial more expensive. With even a few dozen weights inside the block, we already need a better way to choose which combinations to try.

## Can a rounding decision learn?

Take the middle layer’s repaired weight of 2.6. We could round down to 2 or up to 3. Write the choice as 2 + *h*, where *h* will eventually have to be 0 or 1.

During fitting, let *h* slide between those endpoints. Do the same for the last weight, which lies between 1 and 2. Now a tiny change to either choice moves the block output a little. We can measure which way to move next.

There’s a catch. Try leaving both temporary weights at their original targets for this repair.

> 2.6 × 20/13 = 4

Perfect. Round each to the nearest level and try again.

> 3 × 2 = 6

The temporary answer gave us unwarranted confidence. One remedy is to charge a penalty for leaving a decision halfway between the endpoints. Give the fit some freedom at first, then push it toward definite choices. Always score the exported codes.

### Reading note

Nagel and colleagues develop this approach to learned rounding in [AdaRound, pp. 4–5, Eqs. 21–25](https://arxiv.org/pdf/2004.10568v2#page=4). They place the choices around the original weights. We deliberately gave the middle layer a repair first.

Li and colleagues fit decisions together in [BRECQ, pp. 4–5, §3.2 and Algorithm 1](https://arxiv.org/pdf/2102.05426v2#page=4). They also use information from later layers to give some output errors more weight. Our multiplication example gave each error equal weight.

## Problems

**1. Change the destination.** Keep the first two weights, 1.3 and 2. Replace 20/13 with 15/13. What is the new final target on input 1? Once again compare keeping the middle weight with changing it to 3. Did the better middle answer hurt?

**2. Save a second number.** The two tokens whose desired outputs are 2.6 and 1.4 both reach the layer with input 1. Suppose we can also send a second coordinate, +1 for the first token and −1 for the second. Find a row of two real weights that recovers both outputs. Then choose the best pair of weights from 0, 1, 2 and 3.

**3. Check the missing term.** Write the prediction error as y − ar = d + (t − a)r, with d = y − tr. Square both sides and average over tokens. Which term vanishes at the best real fit? Would it have to vanish on a fresh sample?

**4. Keep a promise.** A block ends immediately before another layer. Two versions of the block have identical outputs on every calibration token. The next layer receives only those outputs and has fixed weights. Can it distinguish the two versions? How could your answer change if a connection carried an intermediate result around the block?

**A small experiment.** Run `python target.py` from the folder containing the [companion program](target.py). Change the final weight as in Problem 1. Predict all the pairs that now give an exact answer.

## Solutions

**1.** The new target is 2.6 × 15/13 = 3. Keeping 2 gives us a choice between 2 and 4 as the closest final answer. Both miss by 1. Changing to 3 lets the last weight be 1 and we get exactly 3. The same middle decision that hurt us before now helps.

**2.** Let the weights be *b* and *c*. Adding the equations *b* + *c* = 2.6 and *b* − *c* = 1.4 gives 2b = 4. The solution is (2, 0.6). The mean of the two squared errors simplifies to (2 − b)² + (0.6 − c)². Each weight can be chosen separately. The best legal row is (2, 1), with error 0.16.

**3.** The cross term is 2(t − a) mean[dr]. Our choice of *t* made mean[dr] zero on the fitting sample. A fresh sample can have a different average product.

**4.** Identical inputs to the same deterministic layer give identical outputs. An extra connection can carry a difference forward even when the two main outputs agree. Include every value that crosses the boundary when defining a block’s output.

**Experiment.** The pairs (1, 3) and (3, 1) both hit 3. Only the second also gives the closest middle answer.

We’ve let the model learn how to round a weight. What could it do if we let it change the weight itself?

[Back to the book plan](README.md)
