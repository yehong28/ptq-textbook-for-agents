# What did the sample miss?

Bytes B and C agreed on every input in Chapter 1’s sample. Would they still agree on the next million? The engineer running the model offers to try both rows and send you a single number.

What would you ask her to send?

## One number for a million inputs

Here are the rows again, along with their outputs when we test the second and fourth weights separately.

| Row | Weights | (0, 1, 0, 0) | (0, 0, 0, 1) |
| --- | --- | ---: | ---: |
| B | (−1, −1, 0, 2) | −1 | 2 |
| C | (−1, 0, 0, 1) | 0 | 1 |
| B minus C | (0, −1, 0, 1) | −1 | 1 |

Suppose she sees each of these inputs half a million times. If you ask for the average difference, she’ll send back zero. The two rows disagree every single time.

Ask her to **square each difference before averaging**. Now she’ll send back 1. A zero would guarantee that B and C agreed on every input she tried. Even one disagreement would leave a positive contribution that nothing else could cancel.

There’s a catch. Tomorrow you might want to compare two other bytes. By then she’ll have discarded the inputs.

What could she save today that would let you check any pair of rows tomorrow?

## Three numbers for two weights

Take a pair of rows that differ only in positions two and four. Call the differences in their weights *a* and *b*. On an input *x*, the difference in their outputs is

> a x₂ + b x₄

For B and C, *a* is −1 and *b* is 1. Leave the letters in place for a moment and square the expression.

> (a x₂ + b x₄)² = a² x₂² + 2ab x₂x₄ + b² x₄²

The weights stay fixed while the inputs go by. So we can average the three products of inputs now and fill in *a* and *b* later.

| Values of (x₂, x₄) | Mean x₂² | Mean x₂x₄ | Mean x₄² |
| --- | ---: | ---: | ---: |
| Always (1, 1) | 1 | 1 | 1 |
| Half (1, 1), half (1, −1) | 1 | 0 | 1 |
| Always (1, −1) | 1 | −1 | 1 |

For B and C the first and last columns of numbers each contribute 1. The middle one gets multiplied by −2. Read down the table and you get mean squared differences of 0, 2 and 4.

Looking at either column of squares alone, you couldn’t tell these samples apart. Everything we learned about the difference between B and C came from observing the two positions **together**.

## A table for the whole row

Give each input position a row and a column in a table. In cell (*i*, *j*), write the average product of inputs at those two positions. Here is the table for two copies of *u* = (1, 1, 1, 1) and eight of *v* = (1, 1, −1, 1).

| H | 1 | 2 | 3 | 4 |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 1 | −0.6 | 1 |
| 2 | 1 | 1 | −0.6 | 1 |
| 3 | −0.6 | −0.6 | 1 | −0.6 |
| 4 | 1 | 1 | −0.6 | 1 |

Check the entry in row 2, column 3. The product is 1 twice and −1 eight times. Its average is −0.6.

This table is the **input second-moment matrix**. Write each input *x* as a column. Its transpose xᵀ is the same list written across a row. The product xxᵀ fills the table for one input.

> H = average of xxᵀ over the sample

Let *e* be the original row of weights minus a compressed row. The signed output error is the single number *ex*. Multiplying it by its transpose squares it.

> (ex)² = (ex)(xᵀeᵀ) = e(xxᵀ)eᵀ

On the right, only the product xxᵀ changes from one input to the next. Averaging gives

> Mean squared output error = e H eᵀ

We can score every byte against the original row with this one table. We can also substitute B minus C for *e* to measure their disagreement.

## A tie and a close race

Look at rows 2 and 4 of *H*. They’re identical. Multiplying on the left by B minus C, or (0, −1, 0, 1), subtracts row 2 from row 4. We get a row of zeros.

The sample is **blind** to that change in the weights. Move any amount from the second weight to the fourth. Every sampled output stays put.

![All original inputs have second and fourth components equal to one. The point (1, −1) leaves that diagonal.](blind.svg)

Chapter 2’s 44-bit row minus its 26-bit row gives (−0.5, −0.5, 0, 1). Subtract half of row 1 and half of row 2 from row 4. Again we get zeros.

Now compare A and B with the original row (−1, −0.40, 0.25, 2). Both keep the outer weights exact. Only positions 2 and 3 contribute to the error. Call the average product at those positions *r*.

| Byte | Errors at positions 2 and 3 | Mean squared output error |
| --- | --- | --- |
| A | (−0.40, 0.25) | 0.2225 − 0.20r |
| B | (0.60, 0.25) | 0.4225 + 0.30r |

For A, the coefficient of *r* comes from multiplying 2 × (−0.40) × 0.25. At *r* = −0.6, A costs 0.3425 and B costs 0.2425.

Replace two copies of *v* with *u*. Now *r* = −0.2. A costs 0.2625 and B costs 0.3625. The race has reversed.

Changing the frequency of familiar inputs can settle the choice between A and B either way. What would it take to separate B and C?

## A test the sample never ran

We want the second and fourth inputs to differ. Let’s give them opposite signs and turn everything else off.

> h = (0, 1, 0, −1)

Before looking at the table, predict which byte will come closer. B kept the last weight exact. C got the second weight closer.

| Row | Output on h | Squared error |
| --- | ---: | ---: |
| Original | −0.40 − 2 = −2.40 | 0 |
| B | −1 − 2 = −3 | 0.36 |
| C | 0 − 1 = −1 | 1.96 |

B wins this test. On the first input of the chapter, (0, 1, 0, 0), C wins. Both tests expose the blind spot. They favor different repairs.

Add one copy of *h* to the original ten inputs. B and C agreed ten times and differed by 2 once. Their mean squared disagreement is now 4/11.

Would you use that number to choose a byte for a language model? We invented *h* because it would separate two rows. We have no idea how often a real token would produce anything like it.

Collect fresh inputs at the layer from text people actually use. The average of (x₄ − x₂)² measures the disagreement on that sample. To choose between B and C, score each against the original outputs on that text.

## Which way should 0.25 go?

Take one *u* and nine *v*. Now *r* = −0.8. We’ve rounded the second weight from −0.40 to zero. The third weight is 0.25. Would you still round it to zero?

Keep both outer weights exact. Call the error in the third weight *b*. Our formula for the two middle positions gives

> Mean squared error = (−0.40)² + 2(−0.40)(−0.8)b + b²

> = 0.16 + 0.64b + b² = 0.0576 + (b + 0.32)²

The square vanishes at *b* = −0.32. We’d like to store 0.25 − (−0.32) = 0.57. The nearest allowed value is **1**.

| Stored third weight | Error b | Mean squared output error |
| --- | ---: | ---: |
| 0 | 0.25 | 0.3825 |
| 1 | −0.75 | 0.2425 |

On nine inputs out of ten, the third input has the opposite sign to the second. Raising the third weight undoes some of the damage from raising the second. The average product told us how far to go.

We found the best third weight given that the second was already zero. Yet byte B, with −1 in the second position and zero in the third, costs just 0.1825.

We made the best repair we could and still lost. In Chapter 4 we’ll ask what happens if we round the weights in the other order.

## Problems

**1. Save a table.** The two inputs are (2, 1) and (0, −1), each seen once. Build *H*. For the weight error row (1, −1), find the mean squared output error directly and again using your table.

**2. A tempting shortcut.** Suppose we subtract the average input from each input before forming *H*. Try this on ten copies of (1, 1) with weight error (1, 0). What score do we get? What error did we lose?

**3. Another blind spot.** After adding *h*, have we tested every direction? Find a nonzero row of four real weights that gives zero on *u*, *v* and *h*. Start by asking what its third weight must be.

**4. When should we round up?** Keep the second weight fixed at zero. Let *v* make up a fraction *p* of the sample and fill the rest with *u*. At what fraction do 0 and 1 tie for the third weight?

**5. Try it on a machine.** Run `python sample.py` from this chapter’s folder. The [program](sample.py) checks the matrix formula for all 256 bytes. Before you run it, predict which of B and C wins if you add two copies of (0, 1, 0, 0) and one copy of *h* to the original ten inputs. Can a majority vote get this wrong?

## Solutions

**1.** The mean squares are 2 and 1. The mean product is 1. The two rows of *H* are (2, 1) and (1, 1). Multiplying on the left by (1, −1) gives (1, 0), so the score is 1. The two signed output errors are both 1.

**2.** Every centered input is zero, so the score is zero. The true output error is 1 every time. Centering erased a constant mistake. This is why we kept the raw products when building *H*.

**3.** Subtracting the outputs on *u* and *v* forces the third weight to zero. The test on *h* forces the second and fourth weights to agree. Set both to 1 and use −2 for the first. The row (−2, 1, 0, 1) works.

**4.** The average product is *r* = 1 − 2p. Moving from 0 to 1 changes *b* from 0.25 to −0.75. The change in cost is 0.50 + 0.80r. At a tie *r* = −0.625, so *p* = 0.8125, or 13 out of 16.

**5.** C saves 0.20 twice. B saves 1.60 once. B wins by 1.20 in total, or 1.20/13 per input. The first ten inputs contributed nothing to the difference.
