# Can the next weight repair the first?

You have two bits to store two weights, 0.44 and 0.42. Each weight has to become either 0 or 1. You have just written a zero in the first position.

Both weights are closer to zero. Yet there is a good reason to write a 1 into the second bit, and an even better reason to wish you could take the first bit back.

## Four possible rows

Suppose nine of our ten inputs are (1, 1). The last is (1, −1). On the first nine, the layer adds the weights to get 0.86. On the last, it subtracts them to get 0.02.

Cover the last column of the table. Which row do you expect to win?

| Bits | Sum | Difference | Mean squared error |
| --- | ---: | ---: | ---: |
| 00 | 0 | 0 | 0.66568 |
| 01 | 1 | −1 | 0.12168 |
| 10 | 1 | 1 | 0.11368 |
| 11 | 2 | 0 | 1.16968 |

The two middle rows do equally well on nine inputs. The tenth breaks the tie. A difference of 1 is slightly closer to 0.02 than −1 is. The winning row, 10, costs [9 × 0.14² + 0.98²] / 10 = 0.11368.

That was easy enough. Now imagine 4,096 weights across a row. Every extra bit doubles the length of the table. Can we get a good answer by choosing one bit at a time?

## What the second weight wants to be

Keep the first zero. For a moment, let the second weight be any real number *t*. On nine inputs our output is *t*. On the tenth it is −*t*.

To get the first nine answers right, we would set *t* to 0.86. To get the tenth right, we would set it to −0.02. What compromise should we make?

With squared error, the best compromise is the average of the ten requests.

> t = (9 × 0.86 − 0.02) / 10 = 0.772

![The mean of nine requests for 0.86 and one for −0.02 falls just left of 0.86.](repair.svg)

You can see why by moving a little to either side of that average. At 0.772, the first nine requests each want another 0.088. The last wants us to give up 0.792. Those pulls balance exactly.

Write *h* for the amount we move. Expand the squares and the terms linear in *h* cancel.

> [9(0.088 − h)² + (−0.792 − h)²] / 10 = 0.069696 + h²

Every move costs something. We have found the best possible second weight, given that the first is zero. The trouble is that 0.772 won’t fit in a bit.

Now round. Of the two legal values, 1 is closer to 0.772. The second weight started at 0.42 and ended at 1. The first decision changed the number we needed to round.

## Write the other bit first

Try the same calculation from the other end. Start by rounding 0.42 to zero. The remaining weight now has to produce 0.86 nine times and 0.02 once. This time the sign of the last request stays positive. The first input coordinate is always 1.

> (9 × 0.86 + 0.02) / 10 = 0.776

That rounds to 1. The finished row is (1, 0), exactly the one that won our four-way contest.

| First decision | Best temporary row | Stored row | Final error |
| --- | --- | --- | ---: |
| Left to zero | (0, 0.772) | (0, 1) | 0.12168 |
| Right to zero | (0.776, 0) | (1, 0) | 0.11368 |

Why should order matter? Both routes began with a sensible choice. Both made the best possible repair while the other weight was free. Both finished with the best legal row available to them. Only one found the best row in the whole table.

This is the risk of a **greedy** decision. Once you write the first bit, half the table disappears. Even a perfect calculation on what remains can miss the row you wanted.

We still have to explain how the second weight knew to move up by exactly 0.352. Repeating ten requests was manageable. A layer may have thousands of weights left to adjust.

## How much can one input predict?

Call the two input coordinates *a* and *b*. When we round 0.44 to zero, the contribution we lose on any given input is 0.44 × *a*. If we add 0.352 to the second weight, we get back 0.352 × *b*.

Why 0.352? Divide the amount we added by the amount we lost. The ratio is 0.8. We were using 0.8 × *b* as a prediction of *a*.

Let’s find that prediction directly. Suppose we guess *a* with *r* times *b*. Averaging the squared misses gives

> mean[(a − rb)²] = mean[a²] − 2r mean[ab] + r² mean[b²].

The three averages are entries of the matrix *H* from Chapter 3. Both squares average to 1. The product is 1 nine times and −1 once, so its average is 0.8.

> 1 − 1.6r + r² = (r − 0.8)² + 0.36

The best multiplier is indeed 0.8. For any sample in which *b* is sometimes nonzero, the same completion of the square gives

> r = mean[ab] / mean[b²].

If the first rounding leaves a shortfall of *e* in the weight, add *e* × *r* to the second. For our row, 0.42 + 0.44 × 0.8 = 0.772. We can work out *r* before we even see the weights.

That answers the question we left in Chapter 3. Round 0.25 to zero first. There the multiplier was −0.8. The shortfall of 0.25 moves −0.40 to −0.60, which rounds to −1. We get byte B and cut the error from 0.2425 to 0.1825.

## When several weights are still free

Here is a case where we need two helpers. Read across each row to see one input to a layer with three weights.

| Input | a | b | c |
| --- | ---: | ---: | ---: |
| First | 1 | 1 | 0 |
| Second | 1 | 0 | 1 |
| Third | 2 | 1 | 1 |

Neither *b* nor *c* can predict *a* perfectly by itself. Together they can. On all three inputs, *a* = *b* + *c*. Lose 0.44 from the first weight and we can add 0.44 to each of the others. Every output is restored.

What if we fitted the helpers separately? The formula on the previous page gives 1.5 for each multiplier. On the third input we would predict 3 instead of 2. We counted some of the same information twice.

Fit the multipliers **together**. For guesses *r* and *s*, write the part left unexplained as *d* = *a* − *rb* − *sc*. At the best fit, two averages must vanish.

> mean[bd] = 0     and     mean[cd] = 0

To see why, change *r* by *h*. The change in mean squared error is −2h mean[bd] + h² mean[b²]. If the first average were nonzero we could choose a sufficiently small step in the right direction and improve the fit. The same argument applies to *s*.

## One calculation for a whole layer

Imagine two rows in the same layer. Both see our original ten inputs. We agree to round the left column first.

| Original row | Left bit | Shortfall | New right weight |
| --- | ---: | ---: | ---: |
| (0.44, 0.42) | 0 | +0.44 | 0.42 + 0.352 = 0.772 |
| (0.70, 0.42) | 1 | −0.30 | 0.42 − 0.240 = 0.180 |

The rows need repairs in opposite directions. They use the same multiplier, 0.8. Every row in a layer can share that calculation if we leave the same columns free.

This is the saving at the heart of **GPTQ**. Choose a common column order. For each column, predict its input from those still to come. Each row rounds its current weight, takes its own signed shortfall and multiplies it by the shared prediction coefficients. Add the resulting adjustments to the remaining weights.

Why can we keep doing this? After a repair, the part we failed to predict has zero average product with every remaining input. So it also has zero average product with every later repair. When we square the total error, the cross term with that earlier miss vanishes on average.

That gives us a fresh, smaller version of the same problem at each step. This cancellation holds for the unpenalized fit. The next page introduces a penalty that can leave some of the correlation in the data.

## Reading the algorithm

If you open the [GPTQ paper](https://arxiv.org/pdf/2210.17323v2#page=5), you will find a triangular matrix where you might expect a list of prediction coefficients. Here is how to read one of its rows.

For our original ten observations, *H* has ones on the diagonal and 0.8 off it. We can split its inverse into a triangular matrix and its transpose, H⁻¹ = TᵀT. This is a Cholesky factorization.

| Row of T | First column | Second column |
| --- | ---: | ---: |
| First | 5/3 | −4/3 |
| Second | 0 | 1 |

Divide the first row by its diagonal entry. You get (1, −0.8). The algorithm subtracts the shortfall times this row. That sets the first weight to its code and **adds** 0.8 times the shortfall to the other weight. In a wider layer, each successive row supplies the multipliers for another repair.

Some samples leave whole directions unseen. In our three-column example, *a* = *b* + *c*, so *H* has no inverse. GPTQ adds a small positive number to each diagonal entry before inversion. This **damping**, omitted in our walk-through, changes the repair. Problem 3 measures it.

### Reading note

Frantar, Singh and Alistarh derive the correction in [Optimal Brain Compression, p. 7, Eq. 7](https://arxiv.org/pdf/2208.11580v2#page=7). Frantar and colleagues explain shared ordering and batched updates in [GPTQ, pp. 4–5, Algorithm 1](https://arxiv.org/pdf/2210.17323v2#page=4). Their Hessian before damping is 2nH because they differentiate a sum over *n* inputs twice. Rescaling the whole factor leaves its row ratios unchanged.

## Problems

**1. Reverse the sign.** Swap the input counts. Now nine inputs are (1, −1) and one is (1, 1). What multiplier predicts the first coordinate from the second? If you round 0.44 to zero first, where does 0.42 move? Find the best legal row by checking all four possibilities.

**2. Find the tipping point.** Let *p* be the share of (1, 1) inputs. With the left bit fixed at zero, when does the right weight round up? Try the reverse order. Find a value of *p* where one order stores two zeros and the other stores a single 1. Ignore exact ties.

**3. Make a smaller repair.** Return to the original ten inputs. Add 0.10 to both diagonal entries of *H*. What is the new multiplier? Compute the mean squared output error on the original ten inputs after the first repair, before rounding the second weight. Why did the error rise?

**4. Check a promise.** With two weights, a fixed grid and no damping, can the left-first procedure ever give a worse mean squared output error than rounding both weights independently? Give a reason. Which step of your argument would need more work with three weights?

### A small experiment

Run `python repair.py` in the folder containing the [companion program](repair.py). It scores each row on the actual inputs. Change the weights to (0.42, 0.44), keeping the inputs fixed. Predict which order will win before looking at the results. What did we give up by insisting that both rows use the same order?

## Solutions

**1.** The mean product is −0.8. The second weight moves to 0.42 − 0.8 × 0.44 = 0.068, then rounds to zero. The errors for 00, 01, 10 and 11 are 0.07432, 0.93832, 0.86632 and 0.13032. This time independent rounding wins too.

**2.** The multiplier is 2p − 1. With the left bit fixed, the other weight becomes 0.42 + 0.44(2p − 1). It exceeds 0.5 for *p* above 13/22. In reverse, 0.44 + 0.42(2p − 1) exceeds 0.5 above 4/7. Try *p* = 0.58. The first order rounds 0.4904 down and gives 00. The second rounds 0.5072 up and gives 10.

**3.** The multiplier falls to 0.8/1.1. The second weight moves to 0.74. Its distance from 0.772 is 0.032, so the error is 0.069696 + 0.032² = 0.07072. The damped fit also charges for moving the weights. It accepts a larger output error to save on that charge.

**4.** Both procedures choose the same first bit. The best legal second weight is the one nearest the minimum of a one-variable quadratic. If the input to that weight is always zero, every choice ties. With two weights still free, rounding one of them can rule out a better pair.

**Experiment.** Swapping the weights swaps the winning order. Sharing an order saves work at the cost of tailoring the order to each row.

So far the original and compressed layers received identical inputs. What happens when an earlier layer has already changed them?

[Back to the book plan](README.md)
