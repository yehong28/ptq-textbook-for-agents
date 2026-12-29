# When is it worth training again?

Two copies of a model start with the same weight, 1.3. One team gets to learn how to round it. The other gets to train the weight again. Both must eventually hand over two bits.

What can the second team do that the first can’t?

## One weight, two rules

Take the last layer of a tiny model. On a particular example the original layer received 2. Our compressed model sends it 1 instead. Keep the earlier layers frozen. We want to copy the original answer.

> Target = 1.3 × 2 = 2.6

The allowed weights are 0, 1, 2 and 3. The arriving input is 1, so we can read the output straight off the weight.

| Weight | 0 | 1 | 2 | 3 |
| --- | ---: | ---: | ---: | ---: |
| Squared error | 6.76 | 2.56 | 0.36 | 0.16 |

The first team must choose between rounding 1.3 down to 1 and up to 2. It chooses 2. No amount of practice will let it choose 3.

The second team can move the underlying weight. If it can push that weight above 2.5, the nearest level will be 3.

Before we pay for training, notice a third option. Given the freedom to test every code, we could have read the winner straight off the table. We’ll come back to this inconvenient fact.

## What exactly gets to learn?

In the last chapter we gave a rounding decision a temporary value between 0 and 1. We could adjust it repeatedly, using the same examples over and over. We kept the original weight to tell us which two levels we were choosing between.

This is one form of **post-training quantization**, or **PTQ**. A different PTQ procedure might fit the scale, learn where to clip a row or refit a whole block. Some of these procedures use gradients, the slopes that tell us how a small change would affect the loss.

In this chapter’s **quantization-aware training**, or **QAT**, the model resumes training. It makes predictions with quantization in effect. We use the loss on those predictions to update a higher-precision working copy of the model weights. Each time we make another prediction we quantize the updated weights again.

Here’s a useful question to ask about a training script. After an update, can the original weight 1.3 itself have changed? In our first run it stays at 1.3. In the second we’ll watch it move. For a hybrid method, ask the question separately at each stage and record the target used there.

### Reading note

[OmniQuant, pp. 3–5, §3.1 and Eq. 1](https://arxiv.org/pdf/2308.13137v3#page=3) gives an example of the distinction. The authors freeze the original weights and use gradients to fit parameters that control clipping and changes of coordinates within a transformer block.

## A staircase has a problem

Write *w* for the working weight. Call the rounded value *q*. Take the nearest integer between 0 and 3, breaking ties in favor of the even integer.

Start at 1.3. Move to 1.31. Did the prediction change? What about 1.49?

![The prediction stays at 1 as the working weight moves from 1.3 to 1.49. At 1.5 the even value 2 wins.](staircase.svg)

All three give 1. The true slope of the prediction with respect to the working weight is zero on every flat part of this staircase. Right at a jump there’s no finite slope to follow.

Suppose we could move *q* directly. Charge half the squared error so that the factor of two will cancel when we take the slope. Increase *q* by a small amount *h*.

> ½(y − q − h)² − ½(y − q)² = −(y − q)h + ½h²

The slope is the coefficient of *h*, namely *q* − *y*. We have a direction we’d like the output to move.

The **straight-through estimator** gives that slope to the working weight. During the forward calculation we round as usual. On the way back we pretend that changing *w* by a little would change *q* by just as much. Our version uses this rule inside the range from 0 to 3 and passes zero slope outside it.

We’ve deliberately used an approximate slope. There’s no promise that the next rounded prediction will improve. We can check by making one.

## Eight updates

Take a quarter of a step against the approximate slope. That fraction, the **learning rate**, tells us how much of the requested correction to apply. Our arriving input is 1. We’ll use the same target 2.6 on every step.

> New w = old w + ¼(2.6 − q)

On the first pass, *q* = 1. Add 0.4 to 1.3 and we have 1.7. The new prediction is 2. For the next few passes the request will be the same each time. Add a quarter of 0.6.

| Updates finished | Working weight | Prediction | Squared error |
| --- | ---: | ---: | ---: |
| 0 | 1.30 | 1 | 2.56 |
| 1 | 1.70 | 2 | 0.36 |
| 2 | 1.85 | 2 | 0.36 |
| 6 | 2.45 | 2 | 0.36 |
| 7 | 2.60 | 3 | 0.16 |
| 8 | 2.50 | 2 | 0.36 |

At update seven we finally reach 3. The next pass sees an overshoot of 0.4, so we give back 0.1. At exactly 2.5 the tie goes to 2. One more update has made the exported model worse.

What should we save? Keep the working weight if we want to resume training. For deployment we need the actual code. If we want to choose among several saved versions, score the codes on separate validation examples.

## Where did the target come from?

We got 2.6 by asking the original model. A model that supplies training targets is called a **teacher**. Training another model to match those targets is called **distillation**.

Suppose somebody gives us a measured answer of 3 for this example. Use it as the **label** and run the same four updates from 1.3. The working weight visits 1.8, 2.05, 2.30 and 2.55. It now predicts 3. The request for another change is zero. Our choice of supervision has changed both the speed and the stopping behavior.

What would a teacher give us in a language model? Imagine two possible next words, *east* and *west*. The text says *east*. The teacher assigns probabilities 0.6 and 0.4. Suppose the student gives *east* probability *p*.

| Supervision | Loss on this position |
| --- | --- |
| Observed word | −log p |
| Teacher | −0.6 log p − 0.4 log(1 − p) |

Both losses use **cross-entropy**. Each possible word contributes its negative log probability, weighted by the target probability. Here we use natural logarithms. Try the ln key on a calculator. A probability of 0.6 costs −ln(0.6), about 0.511. As *p* approaches 1 the observed word costs almost nothing. The teacher’s charge for *west* grows without bound.

### Reading note

[LLM-QAT, p. 3, §2.1](https://arxiv.org/pdf/2305.17888v1#page=3) describes generating text with a pretrained model. [Page 5, Eq. 4 and §3.1](https://arxiv.org/pdf/2305.17888v1#page=5) distinguishes the teacher’s distribution from the sampled words and describes initializing the student. The scalar updates here are our own experiment.

## A fresh input changes the verdict

Take the versions from updates one and seven. They store 2 and 3. We know that 3 wins on the example we used to train.

On a fresh example the original last layer receives 1. This time the compressed model also sends 1. The teacher now wants 1.3. The student has no way to tell these two cases apart.

| Original input | Arriving input | Target | Cost of 2 | Cost of 3 |
| --- | ---: | ---: | ---: | ---: |
| 2 | 1 | 2.6 | 0.36 | 0.16 |
| 1 | 1 | 1.3 | 0.49 | 2.89 |

One fresh example costs the larger weight an extra 2.40. Each example like our first one saves it 0.20. It takes twelve of those savings to cover one such loss.

If the first kind accounts for 90% of future cases, should we deploy 3? On nine examples like the first and one like the second, we save 1.80 and lose 2.40. We should keep 2.

This is why it helps to keep a few old examples when training resumes on new ones. A change that looks like a recovery of the teacher’s behavior on one group can be a loss on another. Pick the mixture for validation before looking at which saved version it favors. Keep a separate sample for the final check.

## What did the extra work buy?

For our single training example, we can count the work exactly. Run the original model once and save its answer. Every method can reuse that one number.

| Method | Student predictions | Backward passes | Code |
| --- | ---: | ---: | ---: |
| Test the two neighbors | 2 | 0 | 2 |
| Test every level | 4 | 0 | 3 |
| Train seven steps | 8 | 7 | 3 |

The last line includes one prediction to check the exported code. A **backward pass** starts with the slope of the loss and works back through the model to find the requested weight changes.

If someone offered you this training run on the strength of the first and last lines alone, you’d have a good reason to decline. Testing four levels gave the same answer. Our gain came from letting the weight reach another code.

For a row with a thousand weights, testing every combination is out of the question. We can still give a cheaper method a fair chance. Start from the same checkpoint, fit on the same examples and match the format exactly. Try improving the rounding or the scale before paying for a full training run.

### Reading note

The authors of [AdaRound, p. 7, “Optimization using STE” and Table 5](https://arxiv.org/pdf/2004.10568v2#page=7) compare two ways to fit a layer. They point out that updating the weights with a straight-through estimate also changes which levels the optimization can reach.

## Would you authorize the run?

Imagine a team with a quality requirement. Its four-bit PTQ model falls short. Two versions pass on the same held-out tests, an eight-bit PTQ model and a four-bit model that resumed training. Either fits on one device.

Here are invented costs for a full rollout. The common cost of the original model has already been paid. The training line includes generating examples, running the teacher and checking the result.

| Version | Preparation | Serving one million requests |
| --- | ---: | ---: |
| Eight-bit PTQ | 2 device-hours | 1 device-hour |
| Four-bit QAT | 14 device-hours | 0.75 device-hours |

Take all the hours to be on the same device type at the same price. We pay twelve extra hours up front and save a quarter of an hour per million requests. We break even at 48 million.

For ten million requests before the next model replaces this one, choose the eight-bit model. For a hundred million, the trained four-bit model saves thirteen hours. Check how often you’ll actually refresh the weights. A service can have a long life and a very short run for any one checkpoint.

Before we authorize training, let’s ask why the four-bit version fell short. Suppose one of the numbers arriving at a layer, an **activation**, is unusually large. Fitting the grid to cover it forces every activation in its group to use widely spaced levels. Could we get a finer step by changing the way we write the very same multiplication?

## Problems

**1. A smaller update.** Start again at 1.3 with the teacher target 2.6. Use a learning rate of 0.10 and the same tie rule. When does the first stored code change? How many updates does it take to reach 3?

**2. Forget the working weight.** After each update, overwrite the working weight with its rounded value. Use the original learning rate of ¼. What happens after the first two updates? Which piece of the training procedure allowed us to cross a long flat stretch?

**3. Choose a teacher.** The teacher gives *east* probability 0.6. Compare two students that give it probabilities 0.6 and 0.9. Which receives the smaller loss under each kind of supervision? Use natural logarithms.

**4. Send the bill twice.** Both versions must be prepared afresh every month. A service handles 60 million requests in two months, split evenly. Which option uses fewer device-hours? What if the team can keep one version of either model for both months?

**A small experiment.** In the folder containing the [companion program](training.py), run `python training.py`. Check the jump at update seven. Then change the teacher target to 3 and predict the first update after which the working weight stops moving. What stays different about the two runs even when the same code comes out?

## Solutions

**1.** The first update gives 1.46. It still rounds to 1. The second gives 1.62 and the code changes to 2. We now add 0.06 each time. Fourteen more updates take us to 2.46. The fifteenth takes us to 2.52. That’s 17 updates in all.

**2.** We move from 1.3 to 1.7 and save 2. Next we move from 2 to 2.15 and again save 2. Every later step repeats the second one. The higher-precision working weight kept the small changes long enough for them to add up.

**3.** With *east* observed, the two losses are about 0.511 and 0.105. The second student wins. With the teacher’s distribution, the losses are about 0.673 and 0.984. The first wins. The second student paid a high price for leaving only 0.1 for *west*.

**4.** Two preparations cost 4 or 28 hours. Add 60 or 45 hours of serving. PTQ wins, 64 hours to 73. With one preparation the totals become 62 and 59, so QAT wins.

**Experiment.** With target 3 we reach 2.55 on update four. Update five leaves it there. With target 2.6 a prediction of 3 still requests a decrease. Two identical exported codes can conceal different working weights and different requests for the next step.

[Back to the book plan](README.md)
