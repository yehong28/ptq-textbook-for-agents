# Which byte should we keep?

Someone has changed one bit in a compressed language model. The weight it affects was originally −0.40. The old version rounded that weight to zero. The new version rounds it to −1.

Would you accept the change?

You have a good reason to send it back. The old weight was off by 0.40. The new one is off by 0.60. Whoever changed the bit owes you an explanation.

Let’s give them four weights and one byte to make their case.

## Reading the byte

Here is one row of weights from a tiny, invented model.

> (−1, −0.40, 0.25, 2)

A byte has eight bits. Divide it into four pairs, one pair per weight. Each pair has four possible patterns, so we need to agree on four numbers they can stand for. For now, take these.

| Bit pair | 00 | 01 | 10 | 11 |
| --- | ---: | ---: | ---: | ---: |
| Weight | −1 | 0 | 1 | 2 |

The table tells us how to read a byte. To write one, we need a rule for picking a pair for each weight. The simplest **quantizer** picks the nearest number on the list. The two outer weights are already there. Both inner weights go to zero.

![Two bytes differ in one bit. A decodes to (−1, 0, 0, 2). B decodes to (−1, −1, 0, 2).](bytes.svg)

Read the second pair in each row. It changes from 01 to 00. That is the entire proposed edit. Both versions use the same eight bits of storage because the decoder already knows the four allowed values. We will pay for that assumption in Chapter 2.

## The sign that changes the answer

What does the model do with the row? It multiplies each weight by the input in the matching position and adds the four products. That sum is one output of a **linear layer**.

A language model reads pieces of text called **tokens**. A token might be a word or part of a word. Earlier layers have turned that token and its context into a list of numbers. In our example the list has four entries.

For our first input, put a 1 in every position. Call this input *u*. Multiplying by 1 changes nothing, so we can just add.

| Row | Calculation on u = (1, 1, 1, 1) | Output |
| --- | --- | ---: |
| Original | −1 − 0.40 + 0.25 + 2 | 0.85 |
| A | −1 + 0 + 0 + 2 | 1 |
| B | −1 − 1 + 0 + 2 | 0 |

A misses by 0.15. B misses by 0.85. So far the proposed change looks terrible.

Now flip the sign of the third input. Before doing the arithmetic, look at the third weight in A and B. Can either compressed output change?

| Row | Calculation on v = (1, 1, −1, 1) | Output |
| --- | --- | ---: |
| Original | −1 − 0.40 − 0.25 + 2 | 0.35 |
| A | −1 + 0 − 0 + 2 | 1 |
| B | −1 − 1 − 0 + 2 | 0 |

Both compressed rows have a zero in that position. Neither budges. The original output, though, has moved from 0.85 to 0.35. Now B is closer.

Look again at the two weights that A rounded to zero. On *u* their contributions partly cancel. Losing both costs just 0.15. On *v* they pull in the same direction. Losing both costs 0.65. B gets closer by making the second weight do some of the work of the missing third.

## Seven out of ten

Suppose you found eight copies of *v* and two of *u* among ten inputs to the layer. B wins eight times. Is that enough? A wins its two cases by a much larger margin.

We need to say how much a miss costs. Let’s square the distance between the original and compressed outputs, then average over inputs. This is **mean squared output error**. A miss twice as large costs four times as much.

| Input | Cost with A | Cost with B | Extra cost of B |
| --- | ---: | ---: | ---: |
| u | 0.15² = 0.0225 | 0.85² = 0.7225 | +0.70 |
| v | 0.65² = 0.4225 | 0.35² = 0.1225 | −0.30 |

For every *u*, B costs an extra 0.70. For every *v*, it saves 0.30. With two of the first and eight of the second, we pay 1.40 and save 2.40. Across ten inputs B saves 1.00 in total, or 0.10 per input.

Let *p* stand for the fraction of inputs like *v*. Then the fraction like *u* is 1 − *p*. The same accounting gives us a rule for any mixture.

> Extra cost of B = 0.70(1 − p) − 0.30p = 0.70 − p

![Mean squared output errors for A and B cross when seven of ten inputs are v. At six, A wins. At eight, B wins.](mixture.svg)

At seven copies of *v* the two bills are identical. Replace one *v* with a *u* and A wins. Replace one *u* with a *v* and B wins. The weights never moved.

## Could a third byte beat them both?

A and B were the only proposals on the table. A byte has 256 possible settings. Why settle for either of these two?

There is a tempting answer hiding in the last two tables. On *u* we would like the output 1, the closest integer to 0.85. On *v* we would like 0, the closest integer to 0.35. Find a byte that gives us the pair (1, 0) and we can have the best of both.

Try to build it. The two inputs differ only in position three. If the third weight is 1 or 2, flipping that input takes 2 or 4 away from the output. If the weight is −1, flipping the input adds 2. If the weight is zero, nothing happens.

**The output can only move by an even number.** In fact, for any decoded row with weights *a*, *b*, *c* and *d*, subtract the two sums.

> (a + b + c + d) − (a + b − c + d) = 2c

Our four allowed weights are integers. The outputs must therefore be either both odd or both even. The desired pair (1, 0) is impossible.

| Allowed pair | Closest to 0.85 | Closest to 0.35 | A byte that does it |
| --- | ---: | ---: | --- |
| Both odd | 1 | 1 | A |
| Both even | 0 | 0 | B |

That little table settles all 256 cases. Among the odd pairs, A does as well as possible on each input separately. Among the even pairs, B does. Every byte belongs to one of these two families. Whichever of A and B wins on the mixture is as good as any byte can be.

We have proved something quite strong on two inputs. Let’s see how little it takes to break the tie between two equally good bytes.

## A question we forgot to ask

Here is a third byte, C. Read it in pairs using the opening table.

> 00  01  01  10     →     (−1, 0, 0, 1)

B and C both produce zero on *u* and *v*. B got there by lowering the second weight. C left the second weight at zero and lowered the last one instead. Those two positions always had identical inputs. We could never tell which one had changed by looking at the outputs.

Now give the layer a new input *x* = (0, 1, 0, 0). Only the second weight gets a vote.

| Row | Output on x | Distance from the original |
| --- | ---: | ---: |
| Original | −0.40 | 0 |
| B | −1 | 0.60 |
| C | 0 | 0.40 |

C wins. A million more copies of *u* and *v* would have told us nothing about that difference. One carefully chosen input did.

The examples we use to fit a quantized model are called **calibration data**. We just saw two ways they can mislead us. Even if we have seen both kinds of input, we can be wrong about how often each will occur. And we can entirely miss an input that would distinguish two choices.

So what would you write back to the person who changed the bit?

> “On the ten inputs you sent, the change cuts mean squared error from 0.3425 to 0.2425. Do we have fresh inputs where the second and fourth positions differ?”

That is a useful reply. It says exactly what improved and gives the next experiment a purpose. It also leaves one decision untouched. Who picked −1, 0, 1 and 2 as the four numbers we could store?

## Problems

**1. Read a new byte.** Decode 00 10 01 01. Predict the outputs on *u* and *v*. Which of our first two bytes will it tie on every mixture of those inputs? Find a third input on which the tie breaks.

**2. Change the price of a miss.** Charge the absolute distance from the original output, without squaring it. Does this move the tie between A and B? Now replace *u* with (1, 1, 3, 1). For two of these new inputs and eight copies of *v*, which byte does each rule favor?

**3. Give B a fair chance.** We found an input that favors C over B. Find one that favors B over C. Then describe all inputs on which B and C give exactly the same output. You may use any four real numbers.

**4. Look for the missing output.** A designer offers two new lists of weights, (−1, −0.5, 0, 1) and (−1, 0, 0.5, 1). Assign bit pairs 00, 01, 10 and 11 in order. Which list lets you produce 1 on *u* and 0 on *v*? Write the eight bits. Which step of our proof stopped working?

**5. Choose the next test.** You have eight copies of *v* and two of *u*. You pick a byte using those inputs and report its error on the same ten examples. A colleague offers a second set of ten inputs. What would you do with them? What would change if you used them to choose between B and C?

### A small experiment

The [companion program](one_byte.py) tries all 256 bytes. Before running it, guess how many will share first place when exactly seven inputs are *v*. We proved that two output pairs are best. How many bytes give those pairs?

Run `python one_byte.py` from the folder containing the program. It uses only standard Python. Then change the last entry of *v* to −1 and run it again. Explain what happens to the tie between B and C.

## Solutions

**1.** The row is (−1, 1, 0, 0). Its entries sum to zero and the third weight is zero, so it ties B on both inputs. On (0, 1, 0, 0) the new row gives 1 and B gives −1. Their distances from −0.40 are 1.40 and 0.60.

**2.** The tie stays at 70%. For any target between 0 and 1 the distances to 0 and 1 sum to one. The difference of their squares is their difference times that sum.

On the new input the target is 1.35. The distances are 1.35 for B and 0.35 for A. The extra cost of B is 1 in absolute error and 1.70 in squared error. With eight copies of *v*, B still saves 0.30 apiece. On average B saves 0.04 in absolute error but costs an extra 0.10 in squared error.

**3.** Give the last weight the entire vote with (0, 0, 0, 1). The original and B give 2, while C gives 1. In general B minus C has weights (0, −1, 0, 1). The outputs agree exactly when the second and fourth inputs are equal.

**4.** Subtracting the outputs still gives twice the third weight. To get 1 − 0 = 1, we need the third weight to be 0.5. Only the second list allows it. Try (−1, 0.5, 0.5, 1), encoded as 00 10 10 11. The third weight can now be a half-integer, so twice that weight can be odd.

**5.** Freeze the choice and score it on the fresh inputs. Record the mix and look for cases where the second and fourth positions differ. If you use this set to choose between B and C, it becomes part of model selection. Set aside another sample for a final estimate.

**Experiment.** Twelve bytes give (1, 1) and ten give (0, 0). All 22 tie at seven copies of *v*. Changing the last sign in *v* makes B give −4 and C give −2. The last two rows of the program’s output now disagree.

[Back to the book plan](README.md)
