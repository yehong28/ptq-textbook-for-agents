# Who pays for an outlier?

Someone offers to make the largest input to your layer half as big, without changing a single answer. It sounds like a good deal. Then you find out which weight has to double.

## The number that disappeared

Until now we could spend time choosing how to store a trained weight. The numbers that arrive at a layer as a sentence passes through the model are called **activations**. They change from token to token. To multiply two low-precision vectors, we have to choose codes for these numbers too, as they arrive.

Try it on one input and one row of weights.

> Input (9, 1)     Weights (1, 3)     Output 9 × 1 + 1 × 3 = 12

Give each vector its own step. Take its largest absolute value, divide by three and use these seven multiples of the step.

> −3, −2, −1, 0, 1, 2, 3

This fits in three bits per entry, with one pattern unused. Round to the nearest level. At a tie, choose the even multiple. An all-zero vector stays zero.

| Vector | Step | After rounding |
| --- | ---: | --- |
| Input (9, 1) | 3 | (9, 0) |
| Weights (1, 3) | 1 | (1, 3) |

The output falls to 9. We saved the outlier, 9, exactly. The entire loss came from the other input. Its nearest neighbors on the grid were 0 and 3.

## Accept the offer

Halve the first input and double its matching weight. Before rounding, that pair still contributes 9.

> (9 / 2) × (1 × 2) = 9

The new input is (4.5, 1). Its largest entry is 4.5, so the step falls to 1.5. The second entry, still 1, now rounds **up** to 1.5. The new weights (2, 3) both land exactly on their grid.

![Input 1 falls closest to 0 on a grid with step 3 and closest to 1.5 when the step halves. Only the nonnegative half is shown.](outlier.svg)

> Output after rounding = 4.5 × 2 + 1.5 × 3 = 13.5

We overshot. But we missed by only 1.5 instead of 3. Could we hit 12 exactly? Think about which number should become the largest input for a step of 1.

| Divide by | Rounded input | Rounded weights | Output |
| --- | --- | --- | ---: |
| 1 | (9, 0) | (1, 3) | 9 |
| 2 | (4.5, 1.5) | (2, 3) | 13.5 |
| 3 | (3, 1) | (3, 3) | 12 |

At a divisor of 3 we got lucky. We could triple the first weight without increasing the largest weight in the row. The input step fell from 3 to 1 while the weight step stayed at 1.

There is a small matter left to settle. A linear layer can have thousands of rows. They all read the same input.

## The second row objects

Give that same input to a second row, (5, 9). The original output is 9 × 5 + 1 × 9 = 54.

Try the unmodified input first. The weight step is 3, so the 5 rounds up to 6. We multiply (9, 0) by (6, 9) and recover 54 exactly. Raising the first weight added 9 to the answer. Losing the second input took 9 away.

Now halve the first input. The weights of this row have to become (10, 9). With step 10/3, both round to 10. The new output is 4.5 × 10 + 1.5 × 10 = 60.

| Divide by | Row one, target 12 | Row two, target 54 | Sum of squared misses |
| --- | ---: | ---: | ---: |
| 1 | 9 | 54 | 9 |
| 2 | 13.5 | 60 | 38.25 |
| 3 | 12 | 55 | 1 |

The original offer improved the first output and made the pair worse. A divisor of 3 wins among these three choices if we give the outputs equal weight. If we wanted to choose a divisor for the entire layer, we could repeat this test on each calibration input and average the last column.

Look at how the loss moved. In the last line the activations are exact. The second row’s weights (15, 9) came back as (15, 10). That last unit of error belongs entirely to the weights.

## A change that can’t help

What if we divide **both** inputs by three and compensate in both weights? The input becomes (3, 1/3). Its step is now 1, so the small entry still rounds to zero. The first row becomes (3, 9). Its step grows to 3. The answer is back to 9.

We can predict this without repeating any arithmetic. Write *Q* for the operation that fits our step, rounds to a code and decodes. Multiply every number in a group by a positive factor *k*. The largest magnitude grows by *k*, so the step grows by *k* too. The ratios used to choose codes stay fixed.

> Q(kx) = k Q(x)

If an entire weight group grows by *k* while its matching activation group shrinks by *k*, the factors cancel again in the rounded dot product. Even the errors have changed units together.

This argument assumes that we refit the steps and can store them exactly. A frozen step from yesterday’s traffic or rounding a newly fitted step to a few bits can spoil the equality.

We now know where to look for a useful change. Draw a boundary around each set of values sharing a step. At least one boundary must enclose numbers that we plan to scale differently. In our successful example the 9 shrank while its neighbor stayed put.

## Choosing a divisor before the next token

The first coordinate might be 9 on one token and 7 on the next. We would like to adjust the weights just once. Which divisor should we put in the model?

Look down one input position across the calibration sample. This position is often called a **channel**. Let *a* be its largest absolute activation. In the matching column of the weight matrix, let *b* be the largest absolute weight.

Divide the channel by *d* and multiply the column by *d*. The two peaks become *a/d* and *bd*. If both maxima are positive, there is exactly one way to make them equal.

> a / d = bd     gives     d = √(a / b)

This is the midpoint choice in **SmoothQuant**. The method uses a parameter called α to decide how far to move the large values from one side to the other. Raise the product *ab* to the power α, then divide by *b* to obtain *d*. Three choices are particularly easy to calculate.

| α | Divisor d | New activation peak | New weight peak |
| --- | ---: | ---: | ---: |
| 0 | 1/b | ab | 1 |
| ½ | √(a/b) | √(ab) | √(ab) |
| 1 | a | 1 | ab |

Read across any row. The two peaks still multiply to *ab*. SmoothQuant gives us a way to split that product. We still have to ask whether an even split gives us the most accurate answer.

## A balanced split can lose

Go back to the first weight row alone, (1, 3), and use (9, 1) as our whole calibration sample. This gives us two pairs of channel peaks.

| Channel | Activation peak a | Weight peak b | Product |
| --- | ---: | ---: | ---: |
| First | 9 | 1 | 9 |
| Second | 1 | 3 | 3 |

At α = ½ the first channel gets a divisor of 3. The second gets 1/√3. Dividing by a number smaller than one enlarges that input. Now both vectors are (3, √3).

Before rounding, 3² + (√3)² = 12. Both steps are 1. Both copies of √3 round to 2, so we get 13.

Try the two ends of the table on the previous page.

| α | Input before rounding | Weights before rounding | Rounded output |
| --- | --- | --- | ---: |
| 0 | (9, 3) | (1, 1) | 12 |
| ½ | (3, √3) | (3, √3) | 13 |
| 1 | (1, 1) | (9, 3) | 12 |

In all three rows the largest activation times the largest weight is 9. We couldn’t have made that product any smaller. The first input and its matching weight must still multiply to 9, and each peak is at least as large as the corresponding first entry.

Only the middle row balances the peaks. It is also the only row that gets the answer wrong.

The peaks let us choose a spacing. They tell us very little about what lands between the marks.

## Where does the division happen?

Suppose the preceding layer makes the pair (9, 1) by multiplying a single number *t* by 9 and by 1. For any *t*, the two layers together compute

> 1 × (9t) + 3 × t = 12t.

We can divide the first channel by 3 once, while preparing the model. Replace the 9 in the preceding layer with a 3. Replace the 1 that reads that channel in the next layer with a 3.

> 3 × (3t) + 3 × t = 12t.

The new network performs the same number of multiplications. We **folded** the division into a weight that was already there.

Try adding another reader of that channel. Every reader needs a matching change, including the second row from earlier. If the channel also goes straight into an addition, the path to that addition needs attention too. There may be no weight there to edit.

There is another way to make the largest coordinate smaller. We can mix the two inputs while keeping the length of the vector fixed. Which of the operations between layers will let us do that?

### Reading note

Xiao and colleagues give the matrix identity and the family of divisors in [SmoothQuant, p. 4, Eqs. 3–4](https://arxiv.org/pdf/2211.10438v7#page=4). They write tokens as rows. We use columns. The seven-level examples here are constructed to make the arithmetic visible.

## Problems

**1. The next token.** Keep only the weight row (1, 3). The new input is (6, 1). Compare the unmodified calculation with a divisor of 3 on the first channel. Does yesterday’s winning divisor still help? Remember the tie rule.

**2. Check the boundary.** A four-entry row has groups (1, 2) and (3, 4). Its input has the same grouping. You halve the first two inputs and double the matching weights. Can the rounded output change under our rule? What if all four weights share one step?

**3. A missing channel.** During calibration the second input is always zero. The largest absolute weight in its column is 3. What happens if you use the square-root formula as written? Give a safe way to preserve the original full-precision function on later inputs.

**4. Two readers.** On the last page the preceding layer sends (9t, t) to two readers. The first has weights (1, 3). The second takes the first coordinate directly and adds *t*. You change the producer to (3t, t). How can both readers get their old answers? Which path needs an extra multiplication if the addition has no adjustable weights?

**A small experiment.** Run `python outlier.py` in the folder containing the [companion program](outlier.py). It tries nine integer divisors on the two-row layer. Did we miss a better choice? Three divisors tie for second place. Do they give the same outputs?

## Solutions

**1.** The target is 9. With step 2 the input 1 is exactly halfway between 0 and 2. The even multiple is zero. The layer gives 6. After rescaling, the inputs (2, 1) have step 2/3. The tie at 1 goes to the even multiple 2, giving 4/3. The weights (3, 3) produce 10. The miss shrinks from 3 to 1.

**2.** With matching groups the first group’s steps change by reciprocal factors. Its contribution stays fixed. The other group is untouched. With a shared weight step the invariance can fail. Try input (0, 1, 0, 0). The weight step stays at 4/3. The original second weight, 2, rounds to 8/3 by the tie rule, so the output is 8/3. After rescaling, the second weight is exactly 4. Its input is ½. The output is now 2.

**3.** The divisor would be zero. Leaving it at 1 preserves the channel. More generally, any finite positive divisor paired with its reciprocal preserves the calculation in exact arithmetic. An unseen activation still needs testing.

**4.** Change the first reader’s weights to (3, 3). Its answer stays 12t. The other path now gets 3t instead of 9t. Multiply it by 3 before adding *t* to restore 10t.

**Experiment.** A divisor of 3 still wins. Divisors 5 and 6 both give (13, 55). A divisor of 7 gives (11, 55). All three miss each target by one unit. Squaring hides the change of sign.

[Back to the book plan](README.md)
