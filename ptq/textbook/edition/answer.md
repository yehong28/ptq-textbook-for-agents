# How fast is a correct answer?

At the end of a trial, the engineer who runs the server says, “We finished the queue two minutes earlier.” The engineer who checks the answers says, “We spent more time on each problem we solved.”

Both have done the arithmetic correctly. Would you keep the new model?

## Three clocks

Start with three requests, served one after another on a machine reserved for this job. They take 2, 3 and 10 seconds. The first two answers are correct. The last one fails.

| Question | Calculation | Answer |
| --- | ---: | ---: |
| How long did an attempt take on average? | 15 / 3 | 5 s |
| How long did the successful attempts take on average? | 5 / 2 | 2.5 s |
| How much time did we spend per correct answer? | 15 / 2 | 7.5 s |

The ten seconds spent on a failure appear in the first and third calculations. They vanish entirely from the second.

If you have one hour of machine time and a long queue of similar requests, which number would you use to estimate how many correct answers you can deliver?

At 7.5 seconds per success, an hour buys roughly 480 successes if the same pattern continues. Using 2.5 seconds would promise three times as many. You would need to know which requests were going to fail and skip them for free.

Now let’s give the two engineers a queue with real questions.

## A hundred short programs

In a study of reasoning models, Xinyu Lian and colleagues asked a model to solve programming problems from MBPP. They checked the programs against tests. Look at Qwen3-30B-A3B-Thinking-2507 before and after the authors used GPTQ to store its weights with three-bit codes.

| On the same task | Original, BF16 | GPTQ, three bits |
| --- | ---: | ---: |
| Problems | 100 | 100 |
| Correct programs | 89 | 84 |
| Mean reasoning tokens per attempt | 3,330 | 5,114 |

The counts follow from the reported percentages on 100 questions. BF16 is a 16-bit floating-point format. The last row counts the reasoning part of a response. A complete request also includes reading the prompt and producing the final answer.

Here comes the assumption that makes our calculation an experiment on paper. Suppose the original produces 100 reasoning tokens per second. Give the quantized model 160. Let each rate be constant and run one request at a time. For now we will time only the reasoning.

> Original time = 100 × 3,330 / 100 = 3,330 seconds

> Quantized time = 100 × 5,114 / 160 = 3,196.25 seconds

The server finishes 133.75 seconds earlier. The speed advantage is real inside this example. The trouble starts when we count what came out of the queue.

### Reading note

The lengths and scores come from [Lian et al., Tables 1 and 2](https://arxiv.org/html/2606.25519v2#S5). See §3 and Appendix D for sampling. The times here use the two invented rates and printed mean lengths.

## A finish line for each clock

Divide each time by its number of successes. It costs about 37.42 seconds per correct program with the original model and 38.05 with the quantized model. We finish the queue about 4% earlier and spend about 1.7% more per success.

How fast would the quantized model have to run to win on both counts? First ask how much work we have to do. Then ask how quickly we can do it.

| Work | Original | Quantized | Ratio |
| --- | ---: | ---: | ---: |
| Tokens per attempt | 3,330 | 5,114 | 1.536 |
| Tokens per success | 333,000 / 89 | 511,400 / 84 | 1.627 |

The first ratio gives the speed multiplier needed to tie on time per attempt. The second gives the multiplier needed to tie on time per success. Our choice of 1.60 falls between them.

![As the speed multiplier grows, the time per request falls below the original first, then the cost per success follows.](thresholds.svg)

This works because we counted all the tokens in the trial before dividing. We never had to assume that the correct and incorrect programs took equally long.

If you set a separate requirement of at least 87 correct programs on this test, no amount of extra speed could make 84 pass it.

## The price of starting over

Each attempt has to read a prompt. It might also have to start a tool, run a test or wait for an answer from another machine. Suppose those steps take ten seconds on either system. Should an equal cost on both sides matter?

It cancels when comparing two attempts. When we compare time per success, the original pays that charge 100/89 times per success. The quantized model pays it 100/84 times.

Let *s* be the speed multiplier over 100 tokens per second. Mean reasoning times are now 33.30 and 51.14/*s* seconds. To tie on total time per correct program we need

> (10 + 51.14/s) / 0.84 = (10 + 33.30) / 0.89.

Start on the right. The original can spend about 48.65 seconds per success. To match it at an 84% success rate, the new model may spend about 40.87 seconds per attempt. After the common charge, only 30.87 seconds remain for reasoning.

> Required multiplier ≈ 51.14 / 30.87 ≈ 1.657

The common charge raised the threshold. If the fee alone used up the entire allowance per attempt, even instantaneous generation could do no better than tie.

This argument doesn’t require an automatic retry. Our queue contains a hundred different requests. We are counting the cost of everything we attempted and dividing by the number of useful results.

## Who lost a working program?

The original solved 89 problems. The new model solved 84. Did five people lose a working program?

Mark one square on a sheet of paper for every problem. Circle the 89 original successes. There are eleven squares outside the circle. How many of the 84 new successes could land there?

| Outcome | Smallest change | Largest change |
| --- | ---: | ---: |
| Both correct | 84 | 73 |
| Only the original correct | 5 | 16 |
| Only the new model correct | 0 | 11 |
| Both wrong | 11 | 0 |

At one extreme, the new model loses five successes and gains none. At the other, it loses sixteen and gains eleven. The published totals alone are compatible with both stories. Chapter 15’s paired record would tell them apart.

We also lack the lengths for the problems that both systems solved. The 1,784 extra reasoning tokens per attempt might be concentrated among failures. An average over the whole queue cannot tell us whether a particular successful answer got longer.

We can still make a limited decision. If our only goal is to lower the time spent per correct program on this queue, at the assumed rates, keep the original. If we want to understand which users would have to fix a broken program, ask for the paired outcomes.

## Change the queue

The programming task was one of six reasoning tasks in the study. Suppose instead that we serve all 530 prompts from those six tasks once each. From the same two tables, multiply each task’s mean length by its number of prompts and add.

| Estimated total | Original | Quantized |
| --- | ---: | ---: |
| Reasoning tokens | 3,290,810 | 3,848,310 |
| Correct answers | 388 | 390 |
| Tokens spent per success | 8,481.47 | 9,867.46 |

At zero overhead the new break-even multiplier is about 1.163. A service delivering 1.60 times as many tokens per second would clear that threshold comfortably. It still misses the threshold on the programming task we just examined.

What changed? The model and hardware assumptions stayed fixed. The fraction of requests from each task changed. A service for people writing short programs has little reason to use the mix from a six-task research paper.

If you know how often each type of request arrives, work through a representative day. Multiply each type’s expected time by its expected request count. Add the times. Do the same for expected successes. Divide the two totals at the end. Taking an average of the six task ratios would give a short easy question the same influence as an expensive one if you weighted each task equally.

The [companion calculation](answer.py) uses the six rows from the paper. Totals of tokens are estimates because the authors printed rounded means.

## What would you put into service?

Here is the test I would run before moving the queue. Keep a fresh sample of requests in their original arrival order. Send the same requests to each system with the same stopping rules, answer checker and time limit. Keep every failure. If the system retries, put the retry on the same bill as the first attempt.

Count successful requests over the same amount of occupied device time. For a fixed pool you can also count how many successes finish in an hour. In a busy service, summing request latencies counts overlapping time more than once. Record waiting times separately. Someone stuck at the back of the queue will care about them.

For this example I would keep the original for the programming queue. I would test the smaller model on the mixed queue and look closely at the programming subset before changing anything for those users. A good result on the mixed queue gives us a reason to run that test. It can’t run the test for us.

### Back to the first byte

We began by rounding −0.40 to −1. On one input that was a bad idea. On another it was the best we could do. By the end of the first chapter we knew enough to ask for a fresh input where two positions differed.

At the end of the book the question is still concrete. Which requests will we see tomorrow, what does it cost to answer them, and which answers can people use?

## Problems

**1. A queue with no successes.** A model completes 100 attempts in 80 seconds and none passes. What can you say about seconds per success? What quantity involving the same two measurements is well defined?

**2. Two buyers.** Return to the programming queue without overhead. One buyer wants the queue to finish sooner. The other pays for the time spent per correct program. For each, decide whether to switch at speed multipliers 1.50, 1.60 and 1.70.

**3. A slow tool.** Suppose a mandatory tool takes the same number of seconds per attempt on both models. How long would that have to be for no finite reasoning speed to make the quantized model cheaper per success? Keep the original at 100 tokens per second.

**4. The wrong average.** Two responses each use 1,000 tokens. The first runs at 50 tokens per second and the second at 200. How long do they take together, one after the other? What would you predict by dividing the total tokens by the arithmetic mean of the two rates?

**5. A decision you can defend.** There are enough devices for just one version. A manager shows you the pooled result. One important customer submits only short programming tasks. State a rule for switching that gives the customer a guarantee you can test. Which missing observations would stop you from recommending a switch today?

### A small experiment

Run `python answer.py`. Change the number of times the programming questions occur. Keep every other task fixed. At a 1.60 speed multiplier, how heavily would those questions have to dominate the queue before your decision changed?

## Solutions

**1.** There is no finite observed cost per success to quote. Report zero successes in 80 seconds and a measured rate of zero successes per second. An average time of 0.8 seconds per attempt is also well defined.

**2.** At 1.50 neither buyer switches. At 1.60 the first switches and the second stays. At 1.70 both switch under their stated criteria. The thresholds are 1.536 and 1.627 to three decimals.

**3.** Write *f* for the time per tool call. Even if reasoning took no time, the new cost per success would be *f*/0.84. Equate it to (*f* + 33.30)/0.89. This gives 0.05*f* = 0.84 × 33.30, or 559.44 seconds. At or above that fee a finite positive reasoning time rules out a saving.

**4.** The two responses take 20 and 5 seconds, or 25 seconds together. The arithmetic mean rate is 125 tokens per second, predicting just 16 seconds. The true aggregate rate is 2,000/25 = 80 tokens per second.

**5.** One possible rule requires lower device time per success overall and no more than a one percentage point accuracy loss on the customer’s requests. Specify how uncertainty will be handled before testing. The five-point observed drop on MBPP is a warning. We still need paired outcomes on fresh customer-like requests, measured serving times and enough samples to tell whether the rule holds.

**Experiment.** The original first wins at 150 copies of the hundred programming questions with the other 430 held fixed. Think of this as roughly 97% programming traffic. The exact crossing is sensitive to rounding of the printed means. Repetition changes the weight of the questions. It gives us no new evidence about either model.

[Back to the book plan](README.md)
