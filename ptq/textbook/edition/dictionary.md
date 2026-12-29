# What can one code stand for?

You have one byte to describe two neighboring weights. You could give four bits to each weight. Or you could use all eight bits to name a pair.

Either way the byte has 256 settings. How can the second arrangement buy you anything?

## Four places to put a pair

Shrink the problem to two bits. Give each weight a choice of −2 or 2. The two bits together pick one of four corners of a square.

Now suppose the pairs in our layer tend to lie along a diagonal. We can put all four choices there instead.

![The point (0.5, 1) is farther from the closest square corner than from its closest entry in a diagonal codebook.](codebook.svg)

| Bits | Two independent choices | One choice of a pair |
| --- | --- | --- |
| 00 | (−2, −2) | (−3, −3) |
| 01 | (−2, 2) | (−1, −1) |
| 10 | (2, −2) | (1, 1) |
| 11 | (2, 2) | (3, 3) |

Try encoding (0.5, 1). The nearest corner is (2, 2). Add the two squared misses and you get 3.25. The nearest diagonal pair, (1, 1), costs just 0.25.

Try (−2, 2). The corners get it exactly. The two nearest diagonal pairs each cost 10.

The right column is a **codebook**, a dictionary that tells the decoder which pair to write down for each code. Choosing a whole vector with one code is called **vector quantization**.

We placed those entries by eye. How would we learn them from the layer?

## Let the weights choose their entries

Here are eight pairs from an invented layer. Start a dictionary with the four pairs in the first column. For each of the other four, find the nearest entry by adding the two squared misses.

| Starting entry | Pair that joins it | New entry |
| --- | --- | --- |
| (−3.5, −3) | (−2.5, −3) | (−3, −3) |
| (−0.5, −1) | (−1.5, −1) | (−1, −1) |
| (0.5, 1) | (1.5, 1) | (1, 1) |
| (3.5, 3) | (2.5, 3) | (3, 3) |

Look at the third row. Both pairs will have to accept the same first coordinate. If we give them *t*, their combined bill for that coordinate is

> (0.5 − t)² + (1.5 − t)² = 0.5 + 2(t − 1)²

The best choice is their average, 1. The other coordinate is already 1. Taking the average in each position gives the **centroid** of the assigned pairs.

Repeat two steps. Give every pair its nearest entry. Then move each occupied entry to the average of its pairs. This is the familiar *k*-means procedure, with *k* = 4 here.

The average squared distance per pair falls from 0.50 to 0.25. Try assigning the pairs again. Nobody moves.

Each step has a useful guarantee. The previous choice is still available, so the step can only improve the score or leave it alone. Remember what stayed fixed in this argument. We kept asking about the same eight pairs.

## Nearest to what?

Our dictionary contains (1, 1) and (3, 3). A new row has weights (1, 2.5). Which entry should we write?

If we care about the weights themselves, the first entry wins. Suppose instead this row will see two inputs equally often, (1, 2) and (1, −2). Work out the original outputs first. They are 6 and −4.

| Entry | Squared weight distance | Outputs | Mean squared output error |
| --- | ---: | --- | ---: |
| (1, 1) | 2.25 | 3 and −1 | 9 |
| (3, 3) | 4.25 | 9 and −3 | 5 |

We’ve reversed the choice. An error in the second weight gets doubled on both inputs. Squaring multiplies its cost by four. The average product of the inputs is zero, so the two weight errors have no cross term on this sample.

For an error pair (*a*, *b*), Chapter 3’s table gives

> Mean squared output error = a² + 4b².

Use that distance when choosing an entry. If every pair sees the same factor of four, each coordinate still wants its ordinary average during the fitting step. Multiplying everyone’s bill by four leaves the best compromise unchanged.

Something more delicate happens when the two inputs tend to have the same sign. Chapter 4 taught us how to use the first rounding mistake to adjust the second weight. Which values should we put into the average then?

## The numbers the rounder sees

Take the smallest dictionary that can expose the problem. Each entry now holds one number, either −*s* or +*s*. Both weights in the row (0.90, −0.41) must use this dictionary.

We’ll see (1, 1) three times and (1, −1) once. Both input squares average to 1. Their product averages to 0.5. Call the two decoded weights *q* and *t*, and write *a* = 0.90 − *q* for the first error.

> Mean squared error = a² + a(−0.41 − t) + (−0.41 − t)²

> = 0.75a² + (−0.41 + 0.5a − t)²

Read the last square as a request. Once we choose *q*, the second weight would like to become −0.41 + 0.5*a*. It can repair some of the first mistake. That leaves the first error with a multiplier of 0.75.

For a first guess, fit a shared magnitude to the **original** numbers with those multipliers. Just as we averaged the pairs, we take a weighted average of their magnitudes.

> s = (0.75 × 0.90 + 0.41) / 1.75 = 0.62

Round 0.90 to 0.62. The remaining shortfall is 0.28, so we add 0.14 to the second weight. The number we actually present for rounding is −0.27. It rounds to −0.62.

The first pass costs 0.75 × 0.28² + 0.35² = 0.1813. We fitted the dictionary to the wrong second number. Surely we can improve it now.

## Run it from the beginning

Fit the shared magnitude again, this time to the two numbers we actually rounded.

> s = (0.75 × 0.90 + 0.27) / 1.75 = 0.54

On those numbers, the new dictionary costs 0.75 × 0.36² + 0.27² = 0.1701. A small improvement. Would you keep it?

Start again at (0.90, −0.41). Now we round 0.90 to 0.54. This leaves 0.36 to repair. Half of 0.36 is 0.18, so the second number we round has moved to −0.23.

| Calculation | First entry | Second number seen | Second entry | Cost |
| --- | ---: | ---: | ---: | ---: |
| First pass | 0.62 | −0.27 | −0.62 | 0.1813 |
| Refit on saved values | 0.54 | −0.27 | −0.54 | 0.1701 |
| New pass | 0.54 | −0.23 | −0.54 | 0.1933 |

Check the last line directly. On three inputs the original output is 0.49 and the compressed output is zero. On the fourth they are 1.31 and 1.08.

> [3 × 0.49² + (1.31 − 1.08)²] / 4 = 0.1933

Keep the first pass. Both passes chose the same two signs. The guarantee for fixed data ran out when the new first entry changed the number we gave the second lookup.

The same question arises with pairs. If rounding one pair moves a later pair, replay the whole row before accepting a new dictionary.

## Who shares a dictionary?

Return to the byte that opened this chapter. It names one of 256 pairs. Give each coordinate a 16-bit floating-point slot. A dictionary costs 256 × 2 × 2 = 1,024 bytes.

We have a projection with 1,024 output rows and 4,096 weights per row. Each row contains 2,048 adjacent pairs. The codes alone take 2,097,152 bytes. What happens if we let each row choose its own dictionary?

| Rows sharing one dictionary | Dictionaries | Bytes for dictionaries | Total bytes |
| --- | ---: | ---: | ---: |
| 1 | 1,024 | 1,048,576 | 3,145,728 |
| 8 | 128 | 131,072 | 2,228,224 |
| 1,024 | 1 | 1,024 | 2,098,176 |

In the middle arrangement, consecutive blocks of eight rows share a dictionary. The row number identifies the block. We need no extra field to say which dictionary to use. The entries already contain the decoded weights, so there’s no separate scale.

Chapter 11 will give two more ways to spend exactly **2,228,224 bytes**. Before choosing, we have a question about the rest of the model. Could some other layer put those dictionary bytes to better use?

### Reading note

Liu and colleagues describe the nearest-entry rule and the storage calculation in [VPTQ, pp. 3–4, §2.2](https://arxiv.org/pdf/2409.17066v2#page=3). Their Algorithm 1 groups weights down a column. Our file groups them across a row. The numerical replay adapts the [worked example in §13.6 of the earlier draft](../ch13-14-codebook-fitting-and-storage.md). The sequential update appears in [GPTQ, p. 5, Algorithm 1](https://arxiv.org/pdf/2210.17323v2#page=5).

## Problems

**1. Pay for the corners.** Quantize the eight training pairs using the four corners of the square, then the fitted diagonal dictionary. Find the average squared distance per pair in each case. How many copies of (−2, 2) would you have to add before the corners win? Hold both dictionaries fixed.

**2. Turn up one input.** Return to the pair (1, 2.5). The two equally frequent inputs are now (1, *k*) and (1, −*k*), with *k* positive. At what value of *k* do (1, 1) and (3, 3) tie?

**3. Fit the whole calculation.** Suppose we insist on the signs (+, −) for (0.90, −0.41). Write the actual mean squared output error as a function of *s*. Find the best magnitude. Would the sequential rule choose those signs at that magnitude?

**4. Pay for a longer index.** Keep one dictionary per eight rows. Raise the index from eight to nine bits to get 512 entries. Pack codes tightly within each row. How much does the file grow? Count both places where we must spend more.

### A small experiment

Run `python dictionary.py` in the folder containing the [companion program](dictionary.py). It tries a second starting row, (1.11, −0.20). Predict the sign of the second entry after the first repair. Does the refit deserve another chance on this row?

## Solutions

**1.** The four positive pairs have squared distances 3.25, 1.25, 1.25 and 3.25 to (2, 2), in order of increasing first coordinate. The negative pairs give the same four distances. The corners cost 18 in total, or 2.25 per pair. The diagonal costs 2 in total, or 0.25 per pair.

Each new pair costs the diagonal 10 and the corners zero. One copy brings the diagonal to 12. Two take it to 22, and the corners win.

**2.** The costs are 2.25k² and 4 + 0.25k². They tie at k² = 2, so *k* is the square root of 2.

**3.** Three outputs are zero and the fourth is 2s. The cost is

> [3 × 0.49² + (1.31 − 2s)²] / 4.

Choose *s* = 0.655 to get the fourth output exactly right. The second number presented for rounding is −0.41 + 0.5(0.90 − 0.655) = −0.2875. The signs are indeed (+, −).

**4.** Another bit for each of 2,097,152 pairs takes 262,144 bytes. Doubling the dictionaries’ length adds 131,072 bytes. The total increase is 393,216 bytes.

**Experiment.** The first magnitude is 0.59. The second weight moves up to 0.06 and rounds positive. Refitting gives 0.51. This time replay lowers the cost from 0.4837 to 0.4381. Keep the new dictionary.

[Back to the book plan](README.md)
