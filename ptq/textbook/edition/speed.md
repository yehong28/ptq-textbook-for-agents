# When does a smaller layer run faster?

The projection from Chapter 11 has shrunk from 8 MiB to 2.125 MiB. A colleague divides the two numbers and predicts a speedup of 3.76. At your desk the model feels faster. Once the rest of the class joins you, the advantage nearly disappears.

There is a way to predict this even on a machine that can decode the weights for free.

## Follow one row

Start with a single token. The projection reads its 4,096 input numbers and produces 1,024 outputs. Each output takes a dot product with a different row of weights.

A program on the device, called a **kernel**, can do this a little at a time. Read a packed group, turn its codes into weights close to where the arithmetic happens, and add the products to a running sum. Discard the unpacked weights as soon as their products are in the sum.

Another kernel could first unpack the entire matrix into device memory. Then a familiar matrix multiplication program could read it back. Write down how much weight data crosses the boundary to that memory, assuming each array crosses once in each stated direction.

| Path | Read | Write | Read again | Total |
| --- | ---: | ---: | ---: | ---: |
| Original | 8 | 0 | 0 | 8 MiB |
| Unpack as we go | 2.125 | 0 | 0 | 2.125 MiB |
| Unpack first | 2.125 | 8 | 8 | 18.125 MiB |

A mebibyte, or MiB, is 2²⁰ bytes. The last path moves more weight data than we started with. We will use the middle path in the rest of the calculation.

## A dot product in integers

Could we skip decoding each weight? Take two groups of integer codes. Give the weights step ½ and zero point 1. Give the inputs step 2 and zero point 2.

| Operand | Codes | Centered codes | Decoded |
| --- | --- | --- | --- |
| Weights | (3, 1, 0) | (2, 0, −1) | (1, 0, −½) |
| Inputs | (3, 0, 1) | (1, −2, −1) | (2, −4, −2) |

The ordinary dot product gives 3. Multiply the two middle entries in each position and add. That also gives 3. The steps happen to multiply to 1.

What if the machine multiplies the raw codes? Their dot product gives 9. Write the codes as *c* and *d* at each position. Expand one term.

> (c − 1)(d − 2) = cd − 2c − d + 2

Add this over all three positions. The weight codes sum to 4 and the input codes sum to 4. We get

> 9 − 2 × 4 − 4 + 3 × 2 = 3.

That last 2 appears **once per position**. Adding it only once would have given −1. The weight sum can be saved in advance. The input sum depends on the arriving token.

The product of the two steps can be applied to the complete sum whenever that product is constant across positions. If it changes between groups, rescale each group’s partial sum before adding across groups. Problem 2 gives you a case where the individual steps change and their product stays put.

## Which job takes longer?

Return to the packed projection. For the timing exercise we will unpack the weights as we go and multiply in the same precision as the original layer. We can work out how long two jobs take on an imaginary machine.

The first job is moving data. Suppose the device moves a million bytes per microsecond across the memory boundary we just used. A microsecond is a millionth of a second.

The second job is arithmetic. Suppose the device carries out 200 million arithmetic operations per microsecond. Count a multiplication followed by an addition as two operations.

One input row and its output take 2 × (4,096 + 1,024) = 10,240 bytes at two bytes per number. The packed weights cost 2,228,224 bytes. For one token we have

| Job | Quantity | Time at the assumed rate |
| --- | ---: | ---: |
| Move data | 2,238,464 bytes | 2.238 µs |
| Multiply and add | 8,388,608 operations | 0.042 µs |

Imagine perfect overlap. The arithmetic starts as soon as the first numbers arrive, and we ignore the small delay at either end. The slower job sets the time. Our estimate is 2.238 microseconds.

This calculation is called a **roofline model**. It asks how fast a calculation could run under assumed limits on data movement and arithmetic. We have yet to pay for decoding, address calculations or starting the kernel. All the times in this chapter are modeled.

## A second reader for the same weight

If two tokens need the same projection, a single read can supply a weight to both calculations. The second token adds arithmetic and brings its own input and output. In our ideal case it adds no weight traffic.

Earlier we wrote each input as a column. Here we transpose each input into a row so the batch reads like a list of tokens. Let *m* count these rows. We read the packed matrix once for the whole batch.

> Bytes moved = 2,228,224 + 10,240m

> Operations = 8,388,608m

At our chosen rates, 200 operations take as long as moving one byte. Set the operation count equal to 200 times the byte count and solve for *m*.

> (8,388,608 − 200 × 10,240)m = 200 × 2,228,224

The two times meet at about 70.28 rows. At 71, the arithmetic takes longer. With the original 8 MiB of weights, they meet at about 264.60.

![The time to move the packed matrix starts below the original and crosses arithmetic time at 70.28 rows. The original crosses it at 264.60 rows.](roofline.svg)

The smaller matrix runs out of opportunities to save time on memory traffic first. Beyond the second crossing, both versions wait on exactly the same number of multiplications and additions.

## What the class saw

Let’s put actual numbers from our model next to the prediction of 3.76. For each path take the longer of its two times. Divide the original time by the packed time.

| Rows together | Original | Packed | Modeled speedup |
| --- | ---: | ---: | ---: |
| 1 | 8.399 µs | 2.238 µs | 3.75× |
| 64 | 9.044 µs | 2.884 µs | 3.14× |
| 128 | 9.699 µs | 5.369 µs | 1.81× |
| 256 | 11.010 µs | 10.737 µs | 1.03× |
| 512 | 21.475 µs | 21.475 µs | 1.00× |

When you were alone, generating the next token could send just one row through this projection. When the whole class arrived, the server could group many sequences together. Each used the same weights.

The same thing can happen with one person and a long prompt. During **prefill**, the model processes the tokens already supplied. Many positions are available together. During **decoding**, a single sequence has to wait for the next token before it can use that token as input.

Can we work backwards from the last line and say the packed kernel must tie the original one at 512 rows? No. Suppose unpacking consumes some of the same execution resources as the multiplication. Then the effective arithmetic rate for the packed path could be lower. The grant of free decoding mattered most in exactly the case where it looked least useful to compress.

## A test worth running

Suppose a measurement at 128 rows gives a speedup of 1.20. The table predicts 1.81. Which assumption would you check first?

One useful test is to look for a temporary matrix. The packed path in our calculation needs about 3.375 MiB of total traffic at 128 rows. The extra write and read in the first table would add 16 MiB. Inspect the actual allocations and memory counters at the same boundary. A kernel name alone won’t settle it.

Next keep the file and kernel fixed and vary only the number of rows. Record the input and output shapes, warm the program up, wait for device work to finish before stopping the timer and repeat. Keep the spread of timings. Try at least one shape on either side of each predicted crossing.

Finally measure a whole request. Suppose this projection takes a quarter of the original time and you make it three times as fast. Even if everything else stays fixed, the new request takes

> ¾ + ¼ × ⅓ = ⅚

of the old time. That is a speedup of only 1.20 for the request. Here the same number, 1.20, would be entirely unsurprising. It matters where you placed the timer.

We have assumed that faster versions are equally useful. How do we check that? Start with an experiment so small that we can keep every input to the layer fixed and change only how often it counts.

## Problems

**1. The cost of a temporary.** For one token, include input and output traffic in the path that unpacks the entire matrix first. At the chapter’s rates, how long would the traffic alone take? What if the temporary stays on the near side of the memory boundary?

**2. Two different scales.** Two weight codes are (2, 1), with steps (2, 4). Two input codes are (3, 2), with steps (½, ¼). All zero points are zero. Compare the decoded dot product to the integer one. Then replace the second input step by ½. Which calculation fails?

**3. One more bit of arithmetic.** Use signed codes from −127 through 127 and a dot product of 4,096 terms. Find an upper bound on the absolute sum before scaling. Would a signed 16-bit accumulator suffice for every input? Would a signed 32-bit accumulator?

**4. When can’t the lines meet?** Imagine a machine that carries out 1,000 operations in the time it takes to move one byte. With our projection and two-byte inputs and outputs, will any batch size put arithmetic on the critical path?

**5. A slower packed kernel.** Cut only the packed path’s arithmetic rate in half. Recompute its time at 128 and 512 rows. Does using less memory guarantee that the kernel will win at either size?

### A small experiment

Run `python speed.py`. Change the bandwidth in the [program](speed.py) while keeping the arithmetic rate fixed. Predict which way the crossings move before looking at the new numbers. Then change the weight bytes to include the twelve padding bytes per group from Chapter 11.

## Solutions

**1.** The weight traffic is 2,228,224 + 2 × 8,388,608 = 19,005,440 bytes. Add 10,240 bytes to get 19,015,680. Moving them takes 19.01568 microseconds. If the temporary never crosses the measured boundary, remove both of its trips. It may still consume capacity and time closer to the calculation.

**2.** The weights are (4, 4) and the inputs (1.5, 0.5). Their dot product is 8. The integer dot product is 2 × 3 + 1 × 2 = 8. The two step products are both 1. The change gives inputs (1.5, 1) and a true dot product of 10. The integer sum stays 8. Its two terms now require different multipliers.

**3.** Each product has magnitude at most 16,129. Adding 4,096 gives a bound of 66,064,384. Taking every code to be 127 attains it. The signed 16-bit maximum of 32,767 falls short. The 32-bit maximum of 2,147,483,647 suffices for this calculation.

**4.** Even if all the weights came for free, each row would require 10,240 bytes and 8,388,608 operations. That is 819.2 operations per byte. The machine would finish the arithmetic while still moving inputs and outputs. Extra weight traffic can only strengthen the conclusion.

**5.** At 128 rows the packed arithmetic takes 10.7374 microseconds, longer than the original 9.6993. At 512 it takes 42.9497 microseconds, twice the original. The smaller file loses both times under this assumption.

**Experiment.** More bandwidth brings the arithmetic limit sooner. Extra padding pushes it later. At the original rates the padded matrix of 2,621,440 bytes crosses at about 82.69 rows.

[Back to the book plan](README.md)
