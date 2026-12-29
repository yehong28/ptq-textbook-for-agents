# Where should the levels go?

A colleague has found a better way to store the row (1, 1, 1, 4). You ask for the new byte. She sends you the one you already have.

> 01  01  01  11

## Let the largest weight shrink

Read each pair as a number. The four **codes** are 1, 1, 1 and 3. To recover the weights, multiply each code by the same positive number *s*. We call it the **step** or **scale**. The four numbers we can recover, our **levels**, are 0, *s*, *2s* and *3s*.

You chose a step of 4/3. That puts the top level exactly at 4. Your colleague chose 5/4. Her largest weight comes out a quarter too small.

Who did better? This time we have only the weights. Let’s square the distance from each original weight to its replacement and add the four squares.

| Step | First three weights | Last weight | Sum of squares |
| --- | ---: | ---: | ---: |
| 4/3 | 4/3 each | 4 | 3 × (1/3)² = 1/3 |
| 5/4 | 1.25 each | 3.75 | 4 × (1/4)² = 1/4 |

Your colleague cut the total error by a quarter. All three small weights got a little closer to 1.

Her choice puts 4 outside the range of the grid. An encoder that picks the nearest level has to stop at 3.75. We call this **clipping**. Here we did it on purpose.

How did she know where to stop?

## How much say should the 4 have?

Keep the byte fixed. Each of the three small weights would like a step of 1. The large weight would like a step of 4/3. Try averaging those four requests. You get 13/12, well short of the 5/4 your colleague chose.

To see what the average missed, increase the step by a hundredth. Each of the first three weights grows by a hundredth. The last grows by *three* hundredths. When we square the distances, that factor of three becomes nine.

Write down the total squared weight error for any step.

> D(s) = 3(1 − s)² + (4 − 3s)²

> = 3(s − 1)² + 9(s − 4/3)²

Now the three small weights have three votes between them. The large weight has nine. Take that weighted average.

> (3 × 1 + 9 × 4/3) / 12 = 15/12 = 5/4

We can check that this really is the best step. Expand the squares in the first line. Then gather all the terms containing *s* into a single square.

> D(s) = 12s² − 30s + 19 = 12(s − 5/4)² + 1/4

![Holding the codes fixed gives a bowl-shaped error curve whose minimum is 0.25 at a step of 1.25.](fit.svg)

At 5/4 the square vanishes. Every move away from 5/4 costs something. Even the price of a mistake is right there in the formula. Miss by a tenth and you pay an extra 12 × 0.1² = 0.12.

That settles the choice of step **for this byte**. Change a code and you change how many votes that weight gets.

## Which code means zero?

Try to store the first weight of our old row (−1, −0.40, 0.25, 2). Multiplying any positive step by 0, 1, 2 or 3 will never give us −1.

Give code 1 the job of representing zero. Code 0 can now stand for one step below it. The code we assign to zero is called the **zero point**, written *z*. For a stored code *c* the rule becomes

> Weight = s(c − z)

| Code c | 0 | 1 | 2 | 3 |
| --- | ---: | ---: | ---: | ---: |
| s = 1, z = 1 | −1 | 0 | 1 | 2 |
| s = ½, z = 2 | −1 | −½ | 0 | ½ |

The first line recovers Chapter 1’s grid. Is 1 a good step for byte A? Its codes are (0, 1, 1, 3). Subtract 1 from each and we get (−1, 0, 0, 2). The middle two weights will decode to zero whatever step we pick. Only the outer weights get a vote. Both ask for exactly 1.

Here is a shortcut for any fixed byte and zero point. Write *q* for each code after subtracting *z*. A nonzero *q* asks for a step of *w/q* and gets *q*² votes. Multiplying the two gives *wq*.

> Best step = (sum of wq) / (sum of q²)

Use this rule when the denominator and the resulting step are positive. If every *q* is zero, changing the step does nothing.

## A scale for half the row

Both grids on the last page can give us −1. The second also gives us −0.5, quite close to −0.40. Unfortunately its highest level is 0.5. We still have a 2 to store.

What if we used that second line for just the first two weights?

Divide the row into **groups**. Each group gets its own scale and zero point. Keep every bit of A in place.

| Group | Bits | Step | Zero point | Weights |
| --- | --- | ---: | ---: | --- |
| First two | 00 01 | ½ | 2 | −1, −0.5 |
| Last two | 01 11 | 1 | 1 | 0, 2 |

You can see the gain in a single entry. The second weight used to miss by 0.40. Now it misses by 0.10. The third weight still misses by 0.25. The total squared weight error falls from 0.2225 to 0.0725.

Now send the row to someone who knows the group size and needs the decoding instructions. Give each scale 16 bits and each zero point two bits. Both steps here fit exactly in half-precision floating point. Count the bits before any padding.

| Groups | Codes | Scales | Zero points | Total |
| --- | ---: | ---: | ---: | ---: |
| One | 8 | 16 | 2 | 26 |
| Two | 8 | 32 | 4 | 44 |

That one improved weight cost us eighteen bits. What did we gain at the output of the layer?

## Can we get those eighteen bits back?

Bring back the inputs *u* = (1, 1, 1, 1) and *v* = (1, 1, −1, 1). Our new row gives 0.5 on both. Try to match those outputs with a single scale.

Byte A used to give 1 on both inputs. Halve its scale and both outputs halve. Here are the two offers side by side.

| Bits | Decoded row | On u | On v |
| --- | --- | ---: | ---: |
| 44 | (−1, −0.5, 0, 2) | 0.5 | 0.5 |
| 26 | (−0.5, 0, 0, 1) | 0.5 | 0.5 |

It’s worth pausing over how good that common answer is. Take the sample where A and B tied, three copies of *u* and seven of *v*. The original outputs average to

> (3 × 0.85 + 7 × 0.35) / 10 = 0.5.

Any row with a zero third weight must give the same answer on both inputs. Call that answer *a*. We can use the same trick with squares we used to fit the step.

> 0.3(0.85 − a)² + 0.7(0.35 − a)² = (a − 0.5)² + 0.0525

Both rows do as well as any constant answer can. We can save the eighteen bits on this sample.

Look at the last weight. Cutting it in half should have lowered every output by 1. Changes to the first two weights hid the entire loss. Which changes in a row can our calibration inputs see? How would we find the ones they miss?

## Problems

**1. Move zero.** A decoder receives 10 00 01 11, with step 1/4 and zero point 2. What four weights does it recover? If you had to encode 0.60 with these settings, what would come back? How far outside the grid was 0.60?

**2. Make the last weight larger.** Change (1, 1, 1, 4) to (1, 1, 1, 8). Keep zero point 0 and codes (1, 1, 1, 3). Fit the best step. Now pick the nearest code to each original weight at that step. Which codes change? Fit the step once more and compare the two sums of squared weight errors.

**3. Share the instructions.** A row of 128 weights uses two bits per code, a 16-bit scale and a two-bit zero point per group. Use groups of 32. How many bytes do you need if all bits fit together without gaps? What if the decoder already knows that every zero point is 1?

**4. Spend the eighteen bits.** Find an input on which the 44-bit row is exactly right and the 26-bit row is wrong. Can you find an input that favors the cheaper row?

**A small experiment.** Run `python levels.py` in the folder containing the program. Change the number of copies of *v* from seven to eight. Predict the best constant answer before running it again. Does either row in the last table still give that answer?

## Solutions

**1.** Subtract 2 from each code to get (0, −2, −1, 1). Multiply by 1/4 to get (0, −0.5, −0.25, 0.25). The largest level is 0.25. The value 0.60 lies 0.35 above it and comes back as 0.25.

**2.** The step is (3 + 3 × 8) / (3 + 9) = 9/4. The row becomes (2.25, 2.25, 2.25, 6.75). All four weights miss by 1.25, for a total of 6.25 after squaring.

Each 1 is now closer to zero than to 2.25. The codes become (0, 0, 0, 3). Only the last weight gets a vote, so the new step is 8/3. We recover (0, 0, 0, 8) with total error 3. We found a better byte by giving the codes another turn.

**3.** Four groups cost 4 × 18 = 72 bits alongside 256 bits of codes. The 328 bits fit in 41 bytes. Knowing the zero points saves eight bits, leaving 40 bytes.

**4.** On (0, 0, 0, 1) the target is 2. The larger row gives 2 and the smaller gives 1. Now try (0, 1, 1, 0). The target is −0.15. The cheaper row gives 0, closer than −0.5.

**Experiment.** The average falls to 0.45. Both rows still give 0.5. For the cheaper row, changing its single step to 0.45 would match the new average exactly in real arithmetic. A 16-bit floating-point step would get very close.
