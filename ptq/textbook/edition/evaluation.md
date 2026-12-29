# Did the model get better?

Two people test the same compressed model on the same story. One says the model got better. The other says it got worse. They send you their programs. Both give exactly the numbers they reported.

Here’s the entire story.

> “The town clock struck thirteen and every train stopped.”

## Which word would surprise you?

For this experiment, each word is a token. Ignore punctuation. The first evaluator reads four tokens at a time. At the start of each group she gives the model the first word and asks it to predict the next one.

After each prediction she shows the model the word the writer actually used. She finishes the group, clears the context and starts again. She drops any group shorter than four.

| Group | Given for free | Words scored |
| --- | --- | --- |
| First | The | town, clock, struck |
| Second | thirteen | and, every, train |
| Left over | *stopped* is dropped | None |

She scored six words. The clock struck *thirteen*, and the model never had to see that coming. The last word, *stopped*, fell off the end.

The second evaluator also lets the model see at most three earlier words at a time. She scores every word after *The*. To score *thirteen*, she shows the model *town clock struck*.

Let’s give these two readers some probabilities to work with. We’ll invent the numbers so we can trace the entire disagreement to a single word.

## How expensive is a surprise?

After reading *The*, a model assigns a probability to every possible next token. Suppose the probability it assigns to *town* is 1/4. After reading *The town*, it gives *clock* a probability of 1/8.

The probability of getting both words in that order, given *The*, is

> 1/4 × 1/8 = 1/32.

We used the probability of *clock* **given that town came first**. The words can depend on each other. This product, viewed as a score for the model on the observed continuation, is its **likelihood**.

Multiplying thousands of probabilities soon produces numbers too small to handle comfortably. There’s an easier way. Count how many times we must halve 1 to reach each probability.

| Probability | Halvings | Cost in bits |
| --- | ---: | ---: |
| 1/4 | 2 | 2 |
| 1/8 | 3 | 3 |
| 1/32 | 5 | 5 |

The cost of seeing a token with probability *p* is −log₂ *p*. This works for fractional numbers of halvings too. Adding those costs gives the **negative log likelihood** of the continuation, measured in bits.

The average cost here is 5/2 = 2.5 bits per prediction. Raise 2 to that power to get **perplexity**, about 5.66. A model spreading its probability evenly over *k* choices, always including the observed word, would have perplexity *k*. On the same predictions, lower perplexity means higher likelihood.

## Put thirteen back

Here are the probabilities for our story. To isolate the effect of skipping a word, assume each reader gets the same probabilities wherever both score a word, even if one shows a shorter context.

| Targets | Count | Original probability | Compressed probability |
| --- | ---: | ---: | ---: |
| The six words both scored | 6 | 1/4 each | 1/2 each |
| thirteen | 1 | 1/8 | 1/2,048 |
| stopped | 1 | 1/2 | 1/2 |

The first evaluator sees the original model spend two bits per prediction and the compressed model spend one. Perplexity falls from 4 to 2.

The second sees the compressed model save six bits on the familiar words, then spend eleven bits where the original needed only three. Both spend a final bit on *stopped*.

| Model | Total bits | Bits per prediction | Perplexity |
| --- | ---: | ---: | ---: |
| Original | 12 + 3 + 1 = 16 | 16/8 = 2 | 4 |
| Compressed | 6 + 11 + 1 = 18 | 18/8 = 2.25 | 4.76 |

Eight extra bits on one word outweighed six small improvements. Now perplexity rises.

On a real passage, even the six common targets can be different tests. The first reader asks for *and* after *thirteen*. The second asks for it after *clock struck thirteen*. To compare two models, keep both the target and the preceding words fixed for every prediction.

![In disjoint blocks of four words thirteen goes unscored. The sliding context gives the model town clock struck before asking for thirteen.](context.svg)

## Read the evaluator

The first reader followed a real convention. Open the GPTQ repository’s evaluator for OPT models. Set the block length to four on paper and imagine passing in our nine tokens.

The code divides the token count by the block length and rounds down. Two complete blocks survive. Within each block it lines up the predictions at positions 1, 2 and 3 with the tokens at positions 2, 3 and 4.

At the end there’s a puzzle. The code multiplies each block’s **mean** loss by four, adds the results, then divides by eight. Didn’t we score six words?

Call the two sums of token losses *a* and *b*. The code computes

> [4(a/3) + 4(b/3)] / 8 = (a + b) / 6.

The factors cancel because both blocks have the same number of targets. If we keep a short final block, use its actual target count. Add the losses and divide by the total count before converting to perplexity.

The code calls this mean loss **cross-entropy**. It uses natural logarithms and exponentiates the mean. We used base two and raised two to the mean. Both recover the same perplexity.

### Reading note

See [GPTQ, opt.py, lines 127–128, 158–161 and 216–225](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/opt.py), revision `2d65066`. For WikiText-2, [datautils.py, lines 10–18](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/datautils.py) joins test rows with two newlines before tokenization. To repeat a score, preserve those separators, the tokenizer, any special tokens and the block boundaries. Our four-token blocks illustrate the loop.

## A worse probability and a right answer

Ask a different question about the story. How many times did the clock strike? Give the model three possible answers and ask it to pick whichever it considers most likely.

| Model | Twelve | Thirteen | One | Choice |
| --- | ---: | ---: | ---: | --- |
| Original | 0.41 | 0.40 | 0.19 | Twelve |
| Compressed | 0.36 | 0.38 | 0.26 | Thirteen |

The compressed model assigns less probability to the right answer. It gets the question right because its support for *twelve* fell even more. The lead of the correct answer over its strongest rival went from −0.01 to +0.02.

These probabilities belong to the new question. In the earlier test the model had yet to read *thirteen*. Now it can see the whole story.

Suppose we ask both models the same hundred questions and each gets eighty right. Did they solve the same ones? Keep the question identifiers and pair the scores.

| Paired scores | Compressed right | Compressed wrong |
| --- | ---: | ---: |
| Original right | 72 | 8 |
| Original wrong | 8 | 12 |

Sixteen questions changed hands. Eight improvements exactly paid for eight regressions. Those sixteen pairs are called **discordant** because the two correctness scores differ.

On the twelve questions both models missed, they may even have chosen different wrong answers. A table of correct and incorrect scores can’t tell us. Save the answers too.

## How many independent stories?

For the hundred questions on the page, the difference in accuracy is exactly zero. What if we care about the next hundred?

Give each question a number *d*. Write +1 for a new success, −1 for a lost success and zero for a tie. The average of these numbers is the gain in accuracy. We have eight of each sign, so the average is zero and the sum of their squares is 16.

Suppose the questions were sampled independently from the same population. To estimate how much the average would vary across new samples, take the sample standard deviation of *d* and divide by the square root of the number of questions. This is the **standard error** of the paired average.

> Estimated variance of d = 16/99

> Standard error = square root of [16/(99 × 100)] ≈ 0.040

That’s about four percentage points. We used 99 because we estimated the mean from the same hundred observations. For a nonzero mean, subtract it from each *d* before squaring.

Now imagine the hundred questions came from just 25 independently sampled stories, four questions each. Within a story all four scores changed in exactly the same way. Average within each story. We have two stories at +1, two at −1 and 21 at zero.

> Standard error = square root of [4/(24 × 25)] ≈ 0.082

Same table. Twice the uncertainty. The extra questions gave us four chances to observe the same mistake.

## Sixteen more programs that worked

In *Broken on Arrival*, Aditi Patodiya reports a comparison on 164 programming problems from HumanEval+. A Phi-3.5-mini build solved 21. Adding a calibration step using a matrix of importance weights raised the count to 37.

Why compare with 21? The registry version solved **zero**. In the rebuild, changing the precision of 32 attention tensors had already raised the count to 21. The comparison from 21 to 37 holds that choice fixed.

How many programs did calibration fix? The published totals alone allow either of these hypothetical tables.

| Possibility | Both solve | Lost | Gained | Both fail |
| --- | ---: | ---: | ---: | ---: |
| Every old success survives | 21 | 0 | 16 | 127 |
| No old success survives | 0 | 21 | 37 | 106 |

The gain is sixteen either way. How surprising is that gain if each independent discordant problem has even odds of going either way?

In the first table all sixteen tosses went alike. The chance of seeing either extreme is 2/65,536. In the second, at least 37 of 58 tosses must go the same way. The chance is about 0.048.

This is the exact two-sided **McNemar test**. The paper reports 0.007 for its actual pairing. Our two invented pairings show why we need the problem identifiers to check it.

See [Patodiya, pp. 5–6, Figure 3 and its caption](https://arxiv.org/pdf/2609.05881v3#page=6) and [the scoring setup on p. 4, Table II](https://arxiv.org/pdf/2609.05881v3#page=4).

## Four runs on the same questions

What if the compressed model was unusually lucky in the text used to calibrate it? More questions about the same model won’t settle that.

Build it again. Change the random seed that selects the calibration examples. When comparing two fitting rules, give both the same examples on each run. Save their identities. The same seed can produce different samples if the programs draw random numbers in different orders.

Here’s an invented comparison on a fixed hundred questions.

| Calibration draw | Rule A correct | Rule B correct | Gain for B |
| --- | ---: | ---: | ---: |
| First | 80 | 80 | 0 |
| Second | 81 | 79 | −2 |
| Third | 79 | 81 | +2 |
| Fourth | 78 | 82 | +4 |

The four paired gains average one percentage point. We have four draws of calibration data. We still have only a hundred distinct questions. A standard error across the four gains describes variation from rebuilding on this fixed test, assuming independent draws and other randomness held fixed.

Jiang, Chen and Tian average four paired calibration differences within each model before comparing across models in [When Calibration Data Matter, p. 4, “Metrics and uncertainty”](https://arxiv.org/pdf/2611.11079v1#page=4).

We’ve counted an answer as one success or one failure. What if the new model takes twice as long to discover it’s wrong? In the last chapter we’ll put a clock beside the score sheet.

## Problems

**1. Give the clock a chance.** Keep all the other probabilities in our story fixed. How much probability must the compressed model give *thirteen* to tie the original on all eight predictions? How much would this change the score on the two disjoint blocks?

**2. Keep the tail.** Append *early* to the story. Now the final block is *stopped early*. Keep it as a separate block and give *early* a loss of four bits. Suppose the first two blocks each averaged one bit per prediction. Find the correct average over predictions. What would an equal-weight average over blocks give?

**3. Find the missing pairs.** On the same hundred questions, two systems again get eighty right apiece. Find the smallest and largest possible numbers of discordant questions. What would the paired standard error be in each case under independent sampling?

**4. Count the runs.** Find the standard error of the mean gain in the four-run table. How would you investigate whether a gain transfers to new stories?

### A small experiment

Run `python evaluation.py` in the folder containing the [companion program](evaluation.py). It prints the context for each scored word. Change the disjoint block length from four to three. Keep the probabilities fixed. Predict which words open the new blocks, where *thirteen* moves and whether the winner changes.

## Solutions

**1.** The compressed model has spent seven bits on the other seven words. It can spend nine more to tie at sixteen. That calls for a probability of 1/512. The first reader skips *thirteen*, so that score stays exactly the same.

**2.** The first two blocks contribute six targets and six bits. The last adds one target and four bits. The result is 10/7 bits per target. Giving equal weight to block means gives (1 + 1 + 4)/3 = 2 bits per target.

**3.** If both miss the same twenty questions, every pair agrees and the estimated standard error is zero. An unseen question can still expose a difference. If their mistakes are disjoint, there are forty disagreements. The estimate rises to the square root of 40/9,900, or about 6.36 percentage points.

**4.** The deviations from the mean are −1, −3, 1 and 3 points. Their squares sum to 20. The standard error is the square root of 20/(3 × 4), about 1.29 points. Evaluate both rules on the same fresh stories and keep all questions from one story together when estimating uncertainty.

**Experiment.** The new blocks begin with *The*, *struck* and *every*. Now *struck* is the only context for *thirteen*. The six targets cost the original model twelve bits and the compressed model sixteen bits. The original wins.

[Back to the book plan](README.md)
