# Where would you spend one more bit?

A captioning program has lost most of its periods. It still prints every word. It just runs one sentence into the next.

You can afford to give one of its layers an extra bit per weight. You try two repairs on the same twenty places where a sentence might end.

## Three bytes to spend

Here are the results from a small model we’ll build in this chapter. Layer A reads timing cues. Layer B reads clues in the words.

| Version | Weights upgraded | Extra bytes | Correct decisions |
| --- | ---: | ---: | ---: |
| Original compressed model | 0 | 0 | 8 of 20 |
| Upgrade A | 16 | 2 | 13 of 20 |
| Upgrade B | 24 | 3 | 15 of 20 |

With A we recover five decisions for two bytes. With B we get seven for three. A buys 2.5 correct decisions per extra byte. B buys about 2.33.

If you have exactly three bytes to spare and the sole aim is to get as many decisions right as possible, which offer would you take?

Take B. A gives better value per byte, but its leftover byte can’t buy a third of B. We have to upgrade a whole layer at a time.

There’s another question hiding in the table. What exactly did we measure when we said that B recovered seven decisions? Let’s run the program by hand.

## When does a period appear?

Three small linear layers run in parallel. Each turns a list of numbers into one score. A reads timing, B reads words and C reads pitch. Add their scores. Print a period when the total **exceeds 0.25**.

In each layer the first weight is 0.40. Its input is 1 when a particular clue is present and 0 otherwise. All remaining weights are 1. We’ve made the example this regular so that we can follow every change.

| Format | Allowed weights | Decoded first weight |
| --- | --- | ---: |
| Two bits | 0, 1, 2, 3 | 0 |
| Three bits | 0, 0.5, 1, …, 3.5 | 0.5 |

Each format uses nearest rounding. The program already knows both grids. Upgrading a layer gives an extra bit to every weight, even though only one decoded weight changes.

Of twenty test positions, five need no period and have all inputs zero. Three have a strong signal worth 1 from an unchanged weight and need a period. All versions get those eight right.

Twelve positions remain. Each needs a period. Each has at least one of the three clues and no other signal. The original weights contribute 0.40 per clue, enough to print the period. After two-bit rounding, every clue contributes zero.

Upgrade B alone and a word clue is worth 0.5 again. Seven of the twelve positions have that clue. We’ve just reproduced the last line of the table.

## What makes a layer sensitive?

Look inside one layer before running the classifier. The first weight’s error changes from 0.40 to −0.10. Its squared error falls by 0.15. Every other weight stays exact.

For A, the mean squared weight error falls by 0.15/16. For B it falls by 0.15/24. A looks like the better place to spend a bit by that measure.

The program gets more answers back with B. The word clue occurs more often. Its contribution also happens to carry every one of those seven scores across the decision threshold.

Let’s give **sensitivity** a precise meaning for this problem. Start with the same compressed model each time. Swap in one higher-precision layer, leave the others alone and count the change in correct decisions. Now include C, which has 24 weights.

| Upgrade | Extra bytes | Decisions recovered | Recovered per byte |
| --- | ---: | ---: | ---: |
| A | 2 | 5 | 2.50 |
| B | 3 | 7 | 2.33 |
| C | 3 | 6 | 2.00 |

The three layers together have 64 weights. Packed at two bits each, they occupy 16 bytes. Suppose the writer now has permission to use 22. Which upgrades should fill the six extra bytes?

For the next page, make a prediction. Assume we can add the gains in the table. We’ll come back and test that assumption.

## What fits in six bytes?

Start with the best return per byte. Take A, then B. We expect twelve more correct decisions. One byte remains. The only upgrade left costs three.

What if we pass up A? B and C fit exactly. Their predicted gain is thirteen. That would bring us to **twenty-one correct answers out of twenty**.

That impossible number tells us something about our predictions. First let’s make sure we understand the arithmetic of choosing upgrades. Here’s a way to solve the problem for any number of layers if the gains add.

| Layers considered | 0 bytes | 1 | 2 | 3 | 4 | 5 | 6 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| A | 0 | 0 | 5 | 5 | 5 | 5 | 5 |
| A, B | 0 | 0 | 5 | 7 | 7 | 12 | 12 |
| A, B, C | 0 | 0 | 5 | 7 | 7 | 12 | 13 |

Each cell holds the best predicted gain at or below that budget. To fill the last cell, either skip C and copy the 12 just above, or pay three bytes for C and add its 6 to the 7 in the previous row at three bytes.

> Best gain at six bytes = larger of 12 and 6 + 7.

This is **dynamic programming**. Once we’ve solved the smaller budgets, each new layer poses a choice between two answers we can calculate. The table solves our arithmetic exactly. Which decisions did it count twice?

## Read the answers side by side

Here are the twelve missing periods. Each line groups places where the same clues appear together. An upgraded layer can restore a period wherever its letter appears.

| Clues present | Missing periods |
| --- | ---: |
| A alone | 3 |
| B alone | 1 |
| C alone | 2 |
| A and B | 2 |
| B and C | 4 |

Read down the table for B. One place has B alone, two have A and B, and four have B and C. That makes seven, as promised.

Now add C. Of its six possible successes, four are already in B’s count. C adds just two more. The two upgrades recover nine periods together.

| Upgrades | Extra bytes | Predicted gain | Actual gain | Correct |
| --- | ---: | ---: | ---: | ---: |
| A and B | 5 | 12 | 10 | 18 |
| A and C | 5 | 11 | 11 | 19 |
| B and C | 6 | 13 | 9 | 17 |

Choose **A and C** for these twenty positions. C had the smallest gain per byte, yet every period it recovered was one that A missed. The winning pair leaves a byte unused.

We can finally say where the last missing period went. It occurs at the one place where the words alone told us to stop. Give the program another two bytes and we can afford B as well.

## What can we trust next time?

Keep A installed. If we now swap in B, we recover five more periods. If we swap in C, we recover six. The choice between B and C depends on what we’ve already done.

![Comparing the same twelve missing periods, A and B overlap on two, B and C on four. A and C have no overlap.](overlap.svg)

There’s a way to get the opposite surprise too. Suppose a new input has two weak clues, each of size 0.375. An upgraded layer contributes 0.5 × 0.375 = 0.1875. One upgrade accomplishes nothing. Both together take us past the threshold. Keeping a list of individual successes would miss this possibility.

For a larger model, use the individual swaps to choose a few promising combinations. Keep the examples paired so you can inspect what changed. Run the combinations, including one that your prediction says should lose. Reserve fresh text to check the choice you make.

Carry the byte counts along. An extra bit per weight in Chapter 9’s projection would cost 524,288 bytes before any change to the dictionaries. Chapter 11 holds that projection to 2,228,224 bytes. What can we afford within that limit?

### Reading note

Lee and Song make one choice per layer under a common budget in [Q-Palette, p. 3, Eq. 1](https://arxiv.org/pdf/2509.20214v2#page=3). Their [Appendix E.1, pp. 21–22](https://arxiv.org/pdf/2509.20214v2#page=21) describes both estimating sensitivity with added noise and swapping one quantizer at a time. Their direct swap measures a change in perplexity. We counted periods so we could see the overlap ourselves.

## Problems

**1. Work backwards.** With only four spare bytes, which upgrades fit? Now allow five bytes. Which choice does the dynamic programming table recommend, and which wins when we try it? How much does raising the budget from five to six actually help?

**2. A cost we forgot.** The loader needs one extra byte of instructions for each upgraded layer. Keep the six-byte limit. Reconsider the winner. Then suppose a single byte of instructions can describe all the upgrades together. Does the answer change?

**3. The value of a second look.** Starting with all layers at two bits, repeatedly choose the largest gain per byte among the upgrades that still fit. This time remeasure the gains after each choice. Which pair do you get? Does this procedure always find the best subset? Try the old three-byte budget.

**4. A period we didn’t want.** Add one position with a single timing clue of size 0.55. All other inputs are zero. The editor wants no period. What does the original model do? What happens after upgrading A? Recompute the winner or winners under the six-byte budget.

### A small experiment

Run `python allocation.py` in the folder containing the [companion program](allocation.py). It builds the three layers, rounds their weights and tries every combination that fits. Change the number of positions with A alone from three to zero. Predict the new winner before you run it again.

## Solutions

**1.** At four bytes we can take any single upgrade. B wins with seven recovered periods. At five bytes the table recommends A and B, with twelve predicted recoveries. Running the model gives ten. A and C recover eleven. That remains the best result at six bytes. The last byte buys no extra success.

**2.** The three prices rise to 3, 4 and 4. Only one upgrade fits, so choose B. Sharing one instruction byte leaves five bytes for weights. We can buy A and C again.

**3.** A goes first. B now buys 5/3 extra successes per byte, while C buys 6/3. A and C win. At three bytes the same rule picks A and gets stuck. B alone would do better.

**4.** The full-precision contribution is 0.40 × 0.55 = 0.22, correctly below the threshold. Two bits give zero. Three bits give 0.275, which inserts a period. A and C stay at 19 correct out of 21. A and B stay at 18. B and C rise to 18 because the new position is correct for them. A and C still win.

**Experiment.** Removing the three positions hurts both pairs containing A. Their scores fall to 15 and 16. B and C still get 17 out of the remaining 17. The layer sizes and quantizers are unchanged. We changed which mistakes mattered.

[Back to the book plan](README.md)
