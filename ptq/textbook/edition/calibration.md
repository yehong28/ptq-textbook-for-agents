# Was it the calibration data?

You and a classmate have exported the same layer. Both files take the same space. Both use the fast kernel from Chapter 13. You even saved the inputs and checked them one at a time. Every number agrees.

Your classmate got a different byte. Before looking for a rounding bug, ask where she took the average.

## One guide and four questions

Suppose you kept eight token positions from a guide and two from each of four short questions. To make the arithmetic easy, the guide always produces input *u* from Chapter 1. The questions always produce *v*.

| Source | Documents | Positions each | Input to this layer |
| --- | ---: | ---: | --- |
| Guide | 1 | 8 | u = (1, 1, 1, 1) |
| Questions | 4 | 2 | v = (1, 1, −1, 1) |

You are choosing between the same two bytes as before. On *u*, byte B costs 0.70 more in squared output error than byte A. On *v*, B saves 0.30. If *p* is the share of the average that goes to *v*, we have

> Extra cost of B = 0.70 − p.

Give every token one vote. Eight of sixteen come from questions, so B costs an extra 0.20. You save A.

Your classmate averages within each document first. Four of five documents are questions, so B saves 0.10. She writes B.

## A window gets a vote

The loader hands you windows of two positions each. The guide fills four windows. Each question fills one. Your classmate now averages the error in each window and then averages the eight results.

Which byte does she write?

| Unit with equal weight | Guide share | Question share | Winner |
| --- | ---: | ---: | --- |
| Token | ½ | ½ | A |
| Document | ⅕ | ⅘ | B |
| Window | ½ | ½ | A |

The windows have the same length, so equal window weights give every token the same influence. The guide gets four votes because we cut it into four pieces.

We can give the guide one vote again, even if the loader has to cut it up. Keep the source identifier and count the valid positions from that source. Give each document one fifth of the total weight and share its fifth among its positions.

> One guide position gets 1/40. One question position gets 1/10.

Check the sum. Eight fortieths plus eight tenths is one.

This example uses disjoint windows, each cut from one source, and counts every retained position once. If windows overlap, a position can occur repeatedly. Decide whether each appearance counts. If the loader adds padding to make a batch rectangular, count the positions that actually enter the fit.

## How an average reaches the weights

In Chapter 3 we saved a matrix *H* instead of keeping all the inputs. Every entry was an average of a product. Give each input column *x* a weight *r* and make the weights sum to one. Now the matrix is

> H = sum of r xxᵀ over the saved inputs.

Look at just one entry, the average product of coordinates two and three. The guide contributes +1 at each position. Each question contributes −1.

| Fitting rule | Calculation | Entry of H |
| --- | --- | ---: |
| Equal tokens | ½ × 1 + ½ × (−1) | 0 |
| Equal documents | ⅕ × 1 + ⅘ × (−1) | −0.6 |

We have changed the number that tells the quantizer how often those two features point in the same direction. That can change a repair in Chapter 4, and the repair can change the next code.

There is a common trap here. Suppose your program can only add outer products, so you multiply a saved column by its weight before calling the program. The weight appears on both sides of the product. You have given that column a factor of *r*².

Multiply the column by √*r* instead. In our example a question position deserves four times the weight of a guide position. Make its column twice as large relative to the guide column. Squaring supplies the other factor of two.

## A test with 131,072 saved inputs

Let’s put the two bytes aside. The [companion experiment](../../research_opportunities/pilot/cached_fits.md) uses simulated layers and two kinds of randomly generated inputs. The data file calls them topics A and B. Each topic has its own pattern of correlations. No text or language model was used.

For each fit, take 65,536 vectors from each topic. Keep all 131,072 vectors in place. Label topic B with short windows and topic A with long ones.

| Topic | Vectors per window | Windows | Share by token | Share by window |
| --- | ---: | ---: | ---: | ---: |
| A | 2,048 | 32 | 50% | 20% |
| B | 512 | 128 | 50% | 80% |

Fit twice, once by token and once by window. Each pair uses the same original weights, input order and grids. Both fits use three-bit GPTQ with groups of 32, blocks of 128, and damping of 1% of the mean diagonal. Only the contributions to *H* change.

The experiment repeats this comparison for three layers with 128 inputs and 32 outputs each, using three calibration draws per layer. Both fits in a pair face exactly the same held-out vectors. Each layer reuses those evaluation vectors across draws.

Pick a winner before you read on. If topic B gets 80% of the influence during fitting, how much influence should it get during scoring?

## Score one pair yourself

Your answer depends on where you plan to use the model. We can score a new mixture without fitting either layer again.

For each topic, add up the squared differences between the original and compressed outputs. Divide by the sum of the squared original outputs for that topic. This **relative error** gives us two numbers per fit. A smaller number is better.

Here is the first layer on its first draw. These are the four losses from the [saved results](../../research_opportunities/pilot/cached_demo.csv), rounded to eight decimal places.

| Fitting rule | Topic A | Topic B |
| --- | ---: | ---: |
| Equal tokens | 0.01135943 | 0.01126539 |
| Equal windows | 0.01394776 | 0.01017858 |

Give A a fraction *q* of the score. Give B the rest. Try *q* = ½ first, then *q* = ¼.

> Score = q × loss on A + (1 − q) × loss on B

| Share of A | Token fit | Window fit | Change from token fit |
| --- | ---: | ---: | ---: |
| 50% | 0.01131241 | 0.01206317 | +6.64% |
| 25% | 0.01128890 | 0.01112088 | −1.49% |

To get the first percentage, divide 0.01206317 by 0.01131241, subtract one and multiply by 100. Neither fit changed when we moved to the second line of scores. The only change is what we ask the score to value.

## How often did the answer change?

For each of the nine pairs, compute the percentage change just as we did on the previous page. Then average those nine percentages. Count how often the window fit has the lower score.

| Share of A in the score | Mean change in error | Window fit wins |
| --- | ---: | ---: |
| 50% | +6.57% | 0 of 9 |
| 30% | −0.33% | 5 of 9 |
| 25% | −2.06% | 9 of 9 |

Every pair reversed between 50% and 25%. At 30% the average conceals a close contest.

We can find the exact switch for one pair. On our first draw the window fit costs an extra 0.00258833 on A and saves 0.00108681 on B. Set the two effects equal.

> q × 0.00258833 = (1 − q) × 0.00108681

The switch is near 29.6% A. At 30%, this particular pair still favors tokens. The individual switches range from about 26.5% to 36.6% across all nine pairs.

![Each of the nine pairs of fitted layers changes winners at a slightly different share of topic A.](switch.svg)

These are nine comparisons on three simulated layers. The counts tell us how consistently this example behaves. They cannot tell us the chances of success on a new language model.

If a service expects 25% A on weekdays and 50% A on weekends, ask how many requests arrive on each. A calendar gives each day one vote.

## Was the short context responsible?

It would be easy to tell the following story. Short prompts made topic B easier to learn. Look again at what we did. The windows were labels we put on numbers we had already saved. No token got to see a shorter prefix.

Try swapping the labels. Then give half the vectors in each topic short labels. The table shows the average percentage change from token fitting to window fitting, scored one topic at a time.

| Short windows assigned to | Error on A | Error on B |
| --- | ---: | ---: |
| A only | −9.76% | +24.16% |
| Half of each topic | −0.19% | −0.32% |
| B only | +23.95% | −10.66% |

The advantage follows the extra weight. In the middle row, both topics receive equal shares. Individual vectors within each topic still count differently, so we have no reason to expect exactly zero change.

To test context, we need fresh activations. Keep the same final passage and the same token positions. Run the model twice, once letting those tokens see the whole prefix and once hiding part of it. Save only the aligned positions in the final passage.

Apply both weighting rules to each collection. Keep a mix of window lengths in both. Now we can ask two separate questions. Does shortening the visible prefix matter under the same weighting rule? Does it change the benefit of giving short windows more influence?

## What should stay out of reach?

Imagine finding yesterday’s test question in the guide you used for calibration. Nobody supplied the answer. Should you still be concerned?

If you want evidence about new questions, yes. The model has already supplied calibration vectors for that exact wording. Even a procedure that only computes *H* can give those vectors influence over the fitted weights.

Before cutting windows, split the source documents. Keep related versions of a document together. Check the resulting sets for shared questions, reordered answer choices and copied passages. Read suspected matches. A change of one word can reverse the meaning.

Use one pool to fit the codes and another to choose the procedure. Decide how to weight the topics from the intended workload. Keep a final pool untouched until the choice is fixed. If the final results persuade you to change the mixture or switch methods, evaluate the new choice on fresh examples.

What if you find a duplicate too late? Removing it from the score tells you how the two fitted models did on the remaining questions. To find out what influence it had on calibration, replace the exposed material and fit again. That can change answers to questions that never appeared in the guide.

We have worked hard to give both models the same test. Next we will give them exactly the same passage and discover how two evaluators can still score different words.

## Problems

**1. Count another way.** Split the guide into two windows of four positions. Leave each question in its own window. What share goes to questions under equal window weighting? Which byte wins? How many guide windows can you afford before the winner changes from the original document vote?

**2. Find the bug.** A program gives each question position four times the multiplier of a guide position before forming outer products. It then normalizes the total weight to one. What share of the resulting average goes to questions? Which value replaces −0.6 in the table for *H*?

**3. Choose a workload.** A service sees 1,000 requests each weekday and 500 each weekend day. Topic A accounts for 25% of weekday requests and 50% of weekend requests. Give every request equal weight. Which fit wins on the first simulated pair? What if each day has equal weight?

**4. Catch a false control.** All windows in a calibration experiment contain 512 valid positions. A colleague reports a large gain from giving each window equal weight instead of each token. Name two things you would check before interpreting the result.

### A small experiment

Run `python calibration.py` in the folder with the [companion program](calibration.py). The script includes the nine pairs for short B windows. If the original CSV is available it also checks the other assignments. Change `try_share_a` to 0.35. How many pairs still favor the window fit?

## Solutions

**1.** Questions get four of six votes, or ⅔. Byte B costs an extra 0.70 − ⅔, about 0.0333, so A wins. If we use *g* guide windows, B wins when 4 / (4 + g) exceeds 0.70. One guide window works. Two already reverse the decision.

**2.** Squaring a factor of four gives sixteen. We have equal numbers of positions from the two sources, so questions get 16/17 of the weight. The entry becomes 1/17 − 16/17 = −15/17, about −0.882.

**3.** Of 6,000 requests, 1,250 weekday and 500 weekend requests are A. Its share is 1,750/6,000, about 29.17%. The window fit wins on the first pair. Giving each day one vote gives (5 × 0.25 + 2 × 0.50) / 7, about 32.14%. The token fit wins.

**4.** The two rules give each retained token identical weight in exact arithmetic. Check that the token IDs, masks, ordering and activation vectors really match. Compare normalized matrices before fitting. If those agree, check the grid, damping, column order and repeatability of the solver.

**Experiment.** At 35% A, only one of the nine window fits wins. The mean change is about +1.39%. The [original runner](../../research_opportunities/pilot/cached_fits.py) calls equal-window weighting `document`. The archived windows are artificial groups of vectors. A claim about equal document weights would need source boundaries.

[Back to the book plan](README.md)
