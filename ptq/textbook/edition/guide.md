# A field guide to number formats

You open a file and find four bits, 1010. One reader reports 10. A second gets −6. The third says the weight is 0.5. All three can show their work.

## What does the first bit mean?

For an **unsigned integer**, read the four positions from left to right with place values 8, 4, 2 and 1. The ones in 1010 contribute 8 + 2 = 10.

For a signed integer in **two’s complement**, change the first place value to −8. Now 1010 contributes −8 + 2 = −6.

| Bits | Unsigned range | Two’s complement range |
| --- | ---: | ---: |
| 2 | 0 to 3 | −2 to 1 |
| 4 | 0 to 15 | −8 to 7 |
| 8 | 0 to 255 | −128 to 127 |

Each extra bit doubles the number of patterns. With four bits, a quantizer that wants the same number of levels on either side of zero can use −7 through 7 and leave 1000 unused.

The third reader takes 10 as a code *c*. Code 8 stands for zero. Each step costs a quarter of a unit.

> Decoded weight = 0.25 × (10 − 8) = 0.5

We’ll meet a fourth reader shortly. She reads the first bit as a sign, the next two as an exponent and the last as a fraction. She gets −1.

## Where does the rounding happen?

On a uniform grid, the **scale** *s* is the positive distance between adjacent levels. The **zero point** *z* is the integer code for real zero. These are the instructions for decoding an affine grid.

> Decoded weight = s(c − z)

Set *s* = 0.5, *z* = 1 and use codes 0 through 3. Code zero gives −0.5. Code one gives zero. The largest level is 1.

To encode a weight *w*, divide by the step, round to the nearest integer, add *z* and keep the result within the code range. At an exact tie choose the even integer.

| Weight | Divide by 0.5 | Round | Add 1 | Stored code | Decoded |
| ---: | ---: | ---: | ---: | ---: | ---: |
| −0.25 | −0.5 | 0 | 1 | 1 | 0 |
| 0.25 | 0.5 | 0 | 1 | 1 | 0 |
| 0.75 | 1.5 | 2 | 3 | 3 | 1 |
| 1.80 | 3.6 | 4 | 5 | 3 | 1 |

The last line shows **clipping**. A value beyond the grid lands on the nearest endpoint. Its error can exceed half a step.

On the second line, try adding 1 before rounding. Now 1.5 rounds to 2. The decoded value becomes 0.5. Two programs can both promise ties to even and disagree about a weight.

For the order used in this table, see [GPTQ, quant.py, lines 6–10](https://github.com/IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf/quant.py).

## What fits in sixteen bits?

Both **FP16** and **BF16** use two bytes. In each, a 1 in the sign field means negative. The next field chooses a power of two. The final bits specify a fraction with place values ½, ¼, ⅛ and so on.

| Format | Sign bits | Exponent bits | Fraction bits | Exponent bias |
| --- | ---: | ---: | ---: | ---: |
| FP16, or binary16 | 1 | 5 | 10 | 15 |
| BF16, or bfloat16 | 1 | 8 | 7 | 127 |

For a **normal** number, subtract the bias from the unsigned exponent field and raise 2 to the result. Multiply by 1 plus the fraction and apply the sign. Here’s −1.5 in each format.

> FP16     1   01111   1000000000

> BF16     1   01111111   1000000

Each stored exponent equals its bias, so the power of two is 1. Each fraction is ½. The next number above 1 is 1 + 1/1,024 in FP16 and 1 + 1/128 in BF16. BF16 trades those finer steps for range. Its largest finite magnitude is about 3.39 × 10³⁸. FP16 stops at 65,504.

An all-zero exponent drops the leading 1 and uses the smallest normal power, 2⁻¹⁴ or 2⁻¹²⁶ respectively. This gives zero or a **subnormal**, a smaller value approaching zero. An all-ones exponent gives infinity for zero fraction and NaN, meaning “not a number”, otherwise.

See the numeric limits in PyTorch 2.8.0 for [Half, lines 308–345](https://github.com/pytorch/pytorch/blob/v2.8.0/c10/util/Half-inl.h#L308-L345) and [BFloat16, lines 297–335](https://github.com/pytorch/pytorch/blob/v2.8.0/c10/util/BFloat16-inl.h#L297-L335).

## A floating-point grid you can memorize

Return to 1010. Split it into 1, 01 and 0. We’ll use **E2M1**, with one sign bit, two exponent bits and one fraction bit. Here’s the entire table of magnitudes.

| Exponent bits | Fraction bit 0 | Fraction bit 1 |
| --- | ---: | ---: |
| 00 | 0 | 0.5 |
| 01 | 1 | 1.5 |
| 10 | 2 | 3 |
| 11 | 4 | 6 |

The sign bit is 1, so our fourth reader gets −1. Both signs have a zero. This format spends the last exponent on ordinary numbers, leaving no infinities or NaNs.

Near 1, neighboring values differ by half a unit. Between 4 and 6 the gap is two. A single step can’t describe this grid.

We can still give a block of weights one shared multiplier. Divide by it, choose the nearest table value with the appropriate sign and multiply back. In this example we clip at the endpoints and break ties toward a zero fraction bit.

| Original block | −2 | 3 | 0.625 | 11 |
| --- | ---: | ---: | ---: | ---: |
| Multiplier 1 | −2 | 3 | 0.5 | 6 |
| Multiplier 2 | −2 | 3 | 1 | 12 |

Doubling the multiplier rescues the large weight. It also triples the small weight’s absolute error.

See [Egiazarian and colleagues, p. 3, Figure 1 and accompanying text](https://arxiv.org/pdf/2509.23202v3#page=3) for the E2M1 levels and two ways to store shared multipliers. Our four-weight blocks are for practice.

## How wide is the running sum?

Ask a processor to multiply two signed eight-bit integers. The largest possible product is (−128) × (−128) = 16,384. It fits in a signed sixteen-bit integer. How many of those products can we add before the result no longer fits?

Just one. The second takes us to 32,768. The largest signed sixteen-bit integer is 32,767.

The **accumulator** holds the running sum of products. For a dot product with 4,096 terms, each bounded in magnitude by 16,384, every partial sum has magnitude at most

> 4,096 × 16,384 = 67,108,864.

A signed 32-bit accumulator can hold that much. Check the bound again if subtracting a zero point makes the operands larger, or if the accumulator starts with a bias.

Floating-point sums can lose a contribution even when the total is small. Start at 1 in BF16. Add 1/256. The exact result lies halfway to the next number. If we round to the nearest BF16 value and break ties toward a final bit of zero, we get 1 again.

Add another 1/256 the same way. Still 1. Add both in higher precision first and round only at the end. We get 1 + 1/128, exactly representable.

When reading a kernel, look for the formats of the stored operands, the inputs to the multiplier, the running sum and the final output. The value can change at each conversion.

## What did W4A16 leave out?

**W4A16** usually means four-bit weights and sixteen-bit activations. Add **G128** and we expect groups of 128 values to share some decoding information. We still need the grouping direction, the fields in each group and the rule for a short last group.

Try the scalar layout from Chapter 11. Pack two weight codes per byte across each row. Store one FP16 step and one FP16 offset per group. Multiply the code by the step and add the offset. For the affine grid on the second page, the equivalent offset is −*sz*.

| Row of 130 weights | Code bytes | Steps and offsets | Total |
| --- | ---: | ---: | ---: |
| First 128 | 64 | 4 | 68 |
| Last two, tightly packed | 1 | 4 | 5 |
| Complete row | 65 | 8 | 73 |

That costs 8 × 73 / 130, about 4.49 bits per weight. Padding the final group to full width takes the row to 136 bytes. Chapter 11’s two-plane layout needed 74 bytes for the short version. Each plane finished its own byte.

For full groups the scalar layout costs 68 × 8 / 128 = 4.25 bits per weight. The projection with 1,024 rows and 4,096 columns has 32,768 such groups. We’re back at 2,228,224 bytes.

That’s the weight file under these rules. For device allocation, check the loaded layout. For speed, follow the bytes that actually move.

[Back to the book plan](README.md)
