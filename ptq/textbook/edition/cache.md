# What grows with the prompt?

At 31 tokens a small attention cache holds 3,968 bytes. One token later it holds 2,432. Check the log again. The new token is there. Every old token is there too.

How did adding a token free up 1,536 bytes?

## What attention keeps

Imagine a model reading “The spare key is in the blue bowl.” Much later you ask where the key is. To predict the next word, the model can use numbers it saved when it first read “blue” and “bowl.”

Consider one **attention head**, one of the units that combines information across positions. It produces three vectors at each position.

| Vector | What the head does with it |
| --- | --- |
| Query | Asks which positions matter for the current output. |
| Key | Gets compared with the query to give a score. |
| Value | Supplies the numbers that go into the output. |

When the next token arrives, the head has a new query. It can reuse all the old keys and values. The memory holding them is the **key and value cache**, usually called the **KV cache**.

Give our head 32 numbers in each key and 32 in each value. At two bytes per number it stores 128 bytes per token. At 31 tokens we get 31 × 128 = 3,968 bytes. So far the books balance.

Before we account for token 32, we need to see how using a shorter representation for a key differs from using one for a value.

## A key decides how much we listen

Simplify the whole history to two positions. For the moment each value has just one number, 10 or 20. Suppose the query gives the two keys exactly the same score. The head gives them equal weight and returns 15.

To get a score, take the dot product of the query and the key and divide by the square root of their width. To turn the scores into shares, exponentiate each score and divide by the sum. This rule is called **softmax**.

| Scores | After exponentiation | Shares | Output |
| --- | --- | --- | ---: |
| 0 and 0 | 1 and 1 | ½ and ½ | 15 |
| 0 and ln 3 | 1 and 3 | ¼ and ¾ | 17.5 |

In the second line the score of the second key went up by the natural logarithm of 3. Its share tripled relative to the first. Both shares changed, even though the first score stayed at zero.

Try a different mistake. Leave the scores tied and round the second value from 20 to 19. The shares stay put. The output falls by half a unit.

So when a key changes, look for a redistribution of attention. When a value changes while the keys stay fixed, ask how much attention that value received. If the values happen to be identical, even a spectacular redistribution can leave the answer untouched.

## Which numbers share a scale?

Write a short history on graph paper. Each row is a token and each column is a coordinate of its vector. We could give a scale to a row or to a column.

| Token | First coordinate | Second | Third | Fourth |
| --- | ---: | ---: | ---: | ---: |
| 1 | 1 | 60 | 1 | 3 |
| 2 | 2 | 57 | 3 | 2 |
| 3 | 3 | 54 | 2 | 1 |
| 4 | 1 | 51 | 1 | 3 |

Try two-bit codes with zero point 0. Set the top level to the largest value in the group. For the first row we get levels 0, 20, 40 and 60. The row comes back as (0, 60, 0, 0).

Group down the columns and the first, third and fourth coordinates each have step 1. All three small entries survive in every row. We paid for this by letting the large entries share one coarse step.

There’s a practical catch. When token 1 arrives, we know its whole row. We can only guess what numbers will follow it down a column.

We will follow the choice made in **KIVI**. Group the keys down columns, across tokens. Group the values across coordinates within each token. The little table shows why a column group can help. To decide whether it helps a particular head we would have to inspect its actual vectors and score its outputs.

## The moment the group fills

Return to width 32. Keep a new key in full precision until 32 keys have arrived. Then compress each column of the block. For values, keep the most recent 32 in full precision. When a new value pushes an old one out of that window, compress the old one across its 32 coordinates.

![After token 32, one block of keys is compressed. The full-precision value window slides by one after token 33.](cache-window.svg)

Now decode each code as minimum + step × code. Give every group of 32 numbers a two-bit code per number, a 16-bit step and a 16-bit minimum. Each compressed group costs 96 bits, or 12 bytes. A full-precision group takes 64 bytes.

| Tokens | Key bytes | Value bytes | Total |
| --- | ---: | ---: | ---: |
| 31 | 31 × 64 | 31 × 64 | 3,968 |
| 32 | 32 × 12 | 32 × 64 | 2,432 |
| 33 | 32 × 12 + 64 | 32 × 64 + 12 | 2,508 |

At token 32 we added a key and a value worth 128 bytes. We also compressed 32 groups of keys, saving 32 × 52 = 1,664 bytes. There are our missing 1,536 bytes.

We counted the data we keep after each step. A program might reserve a much larger buffer in advance. Free space inside it need never appear as a drop in the device’s reported allocation.

## Which copy did the query read?

Two programs can end the step with exactly the cache we just counted and still give different answers on token 32.

In one program the head scores the keys and then compresses the completed block. In the other it compresses first and scores the reconstructed keys. How could we tell them apart?

Choose a query that reads only the first key coordinate, with the factor for the head width already canceled. Let the first thirty scores be zero, the next score 1 and the last score 0.49. Give the last position value 1 in the output coordinate we watch. Give all the others zero.

The output in that coordinate is just the final position’s attention share. If its score is *t*, we get

> share = exp(t) / [30 + exp(1) + exp(t)].

The first key column spans 0 to 1. A two-bit grid with endpoints 0 and 1 rounds 0.49 to ⅓. Use real arithmetic for the step here.

| When we read the key | Final score | Output |
| --- | ---: | ---: |
| Before compression | 0.49 | 0.04752 |
| After compression | ⅓ | 0.04091 |

There is a reason to run this peculiar test. [KIVI, Algorithm 1, p. 12](https://arxiv.org/pdf/2402.02750v2#page=12) compresses the full key block before scoring. The [example implementation](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py) forms the scores first in its single-token path. The numbers above are predictions for our toy column. We can check them without running either program.

## The long conversation

Suppose the conversation reaches 1,024 tokens. That is a multiple of 32, so every key is compressed. The last 32 values are still in the window.

We spend three bits per compressed number including the step and minimum. Each number still in the window costs thirteen extra bits. Out of 2 × 1,024 vectors we have 32 expensive ones. Every vector has the same width, so the average is

> 3 + 13 × 32 / (2 × 1,024) = 3.203125 bits per number.

For a conversation of length *L*, the number of uncompressed keys is the remainder when we divide *L* by 32. The number of uncompressed values is the smaller of *L* and 32. Both stay bounded as the conversation grows. The compressed history grows with every block.

Now imagine 32 layers, each storing eight key and value heads of width 128. A single conversation with 32,768 tokens needs

> 2 × 32 × 8 × 128 × 32,768 × 2 bytes = 4 GiB

at 16 bits per number. A gibibyte, written GiB, is 2³⁰ bytes. Count the heads that actually store keys and values. Several queries can share one of those heads.

Once the cache fits, we still have to read it. If the same data gets read many times, is reducing its size enough to make the whole model faster?

## Problems

**1. A large error with no effect.** Keep the two values 10 and 20. Add 50 to both scores in each row of the softmax table. Find the new output without calculating exp(50). Why do implementations often subtract the largest score before exponentiating?

**2. A damaged key.** The two original values are again 10 and 20. The second key’s share rises from ½ to ¾. What would its value have to become to keep the output at 15? What does that tell us about adding up the effects of two separate experiments?

**3. The next boundary.** Predict the persistent bytes in our width-32 head at 63 and 64 tokens. Does the total fall by the same amount as it did at token 32? Explain the difference.

**4. One group, two directions.** In the four-token table, compute the total squared error over all sixteen entries when we group by row. Repeat for columns. Give an example of a query for which the better table by that measure gives worse scores on a particular token.

**5. Room for another request.** Use the 32-layer model on the last page. Apply our 32-token rule with groups of 32 coordinates for values. How many bytes are occupied at 32,768 tokens? Could six such independent conversations fit into 5 GiB reserved for this cache alone, before alignment or allocator overhead?

### A small experiment

Run `python cache.py`. The [program](cache.py) separates the two stages of a step. Set the last score to ⅓. Which difference disappears? Which memory counts change?

## Solutions

**1.** The new shares are identical. Each numerator and the common denominator gain a factor of exp(50), which cancels. The outputs stay 15 and 17.5. Subtracting the largest score keeps the largest exponential at 1 and avoids overflow.

**2.** We need ¼ × 10 + ¾ × value = 15. The value must fall to 50/3. Each change by itself would move the answer. Together they restore it. The changed key also changes the multiplier on the value error.

**3.** At 63 tokens the keys occupy 384 + 31 × 64 = 2,368 bytes. The values take 31 × 12 + 2,048 = 2,420. At 64 the two totals are 768 and 2,432. The drop from 4,788 to 3,200 is 1,588 bytes. This time an old value also leaves the window, saving another 52 bytes.

**4.** Row groups lose the small entries. Their squared losses are 11, 17, 14 and 11, totaling 53. Column groups preserve the small entries but round the second column to 60 throughout. The losses are 0, 9, 36 and 81, totaling 126. A query that reads only coordinate 1 gives exact scores with column grouping. Row grouping erases every one of those scores.

**5.** Three bits for each of 2³¹ numbers cost 805,306,368 bytes. The 32 recent values per head add 32 × 8 × 128 × 32 × 13 / 8 = 1,703,936 bytes. The total is 807,010,304 bytes. Six copies require 4,842,061,824 bytes. That fits within 5,368,709,120 bytes under the stated assumptions.

**Experiment.** The last key is now exactly representable in the ideal grid. Both orders give the same attention share. The number of stored symbols and scales stays the same.

[Back to the book plan](README.md)
