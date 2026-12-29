# What did we actually store?

You have a file from a colleague who has gone home for the weekend. You have the eight weights she intended to send, so you run an easy test. Feed the layer eight ones. The expected answer is 1. Your decoder gives 1.

Monday morning she tells you that you read every group of four weights backwards.

How could your test have passed?

## The first byte

Here is the whole file. Each pair of characters represents a byte, written in hexadecimal. Each digit counts from 0 to 15, with A through F standing for 10 through 15.

> A4   61   86   21   00   3C   00   34

The first byte, A4, is 10 × 16 + 4 = 164. In binary it is 10100100. We know how to read four weights from a byte. In Chapter 1 we started at the left end. This writer started at the right.

![The first pair in A4 occupies the two least significant bits. Reading each pair from right to left gives codes 0, 1, 2 and 2.](packing.svg)

The writer uses three symbols, −1, 0 and 1. Subtract 1 from each code to recover the symbol. Code 3 is reserved. If you find it, stop and check the file.

Reading from the right gives (−1, 0, 1, 1). Reading from the left gives (1, 1, 0, −1). Either way the sum is 1. An input of all ones asks for a sum. It has no way to ask about order.

## Two symbols per weight

The first two bytes contain eight symbols. The next two contain another eight. The writer calls each of these lists a **plane**. To get one weight, read the corresponding symbol from each plane, multiply each by its own scale and add.

The last four bytes store the two scales. Each is a 16-bit floating-point number, with the low byte first. The pairs 00 3C and 00 34 give 1 and ¼. The companion program uses an ordinary binary16 reader to recover them.

| Bytes | Symbols in positions 1 to 4 | Positions 5 to 8 |
| --- | --- | --- |
| A4 61 | −1, 0, 1, 1 | 0, −1, 1, 0 |
| 86 21 | 1, 0, −1, 1 | 0, −1, 1, −1 |

The first weight is −1 + ¼ × 1 = −0.75. Work down the two lists in parallel.

> (−0.75, 0, 0.75, 1.25, 0, −1.25, 1.25, −0.25)

Now you can catch the mistake with a single new test. Feed a 1 into the first position and zeros everywhere else. The correct result is −0.75. The backward reader puts the fourth weight first and returns 1.25.

Testing with each of the eight single-position inputs would recover the entire row. We learned the reason in Chapter 3. For an arbitrary real-valued row, our inputs have to span every direction if we want to detect every possible change.

## How many bits does a choice cost?

Two three-way choices give nine possible pairs. Does a weight cost four bits, a little over three bits, or eight bits?

Try counting the strings we could store. Three bits can distinguish eight possibilities. Four bits can distinguish sixteen. For a single pair to have its own fixed slot, we need four bits. That is what the writer used.

Now put five pairs together. They have 9⁵ = 59,049 possible settings. A 16-bit number has 65,536 settings. We could number the five-pair blocks and spend 16/5 = 3.2 bits per weight on symbols. The decoder would have to pull a requested pair out of a larger number.

As the blocks get longer, the smallest fixed cost per pair approaches log₂ 9, about 3.17 bits. This counts possibilities. Our file still spends four bits on symbols. It spends another four per weight on scales, since it splits their 32 bits across only eight weights.

What happens if we change the two scales to 1 and 1? We can still write all nine pairs, but their sums can only be −2, −1, 0, 1 or 2. Three different pairs now mean zero.

Count the choices the writer can make, the values the reader can recover and the bits the file occupies. They answer three different questions.

## A budget of 2,228,224 bytes

Let’s keep the same layout and use it for a projection, a layer that takes 4,096 inputs and produces 1,024 outputs. It holds 4,194,304 weights. At two bytes apiece the original weights occupy 8,388,608 bytes.

This time a group contains 128 consecutive weights in one row. Each plane needs 128 × 2 = 256 bits, or 32 bytes. Both scales together need four more bytes.

| Field in one group | Bytes | Groups | Bytes in the file |
| --- | ---: | ---: | ---: |
| First plane | 32 | 32,768 | 1,048,576 |
| Second plane | 32 | 32,768 | 1,048,576 |
| Both scales | 4 | 32,768 | 131,072 |
| Total | 68 | 32,768 | 2,228,224 |

To check the group count, divide 4,096 by 128. There are 32 groups per row and 1,024 rows. Every group is full. The reader already knows the dimensions. We have included no file header, bias or gaps between groups.

The cost per weight is now

> 4 + 32/128 = 4.25 bits.

There is a useful reversal here. The file still uses two symbols per weight. Their share of the file grew from half to nearly all of it when we changed just the group size.

Larger groups get to share the bill for a scale. They also have to live with somebody else’s choice of scale. Chapter 2 showed why that can hurt.

## Three files of the same length

Give the same projection and the same byte budget to two more writers.

The first stores one four-bit code per weight. She puts a 16-bit step and a 16-bit offset in each group of 128. Multiply the code by the step and add the offset. The codes cost 64 bytes per group and the instructions cost four. An exact tie.

The second writer stores one byte per pair of weights. He has room for 256 pairs in a dictionary, with two 16-bit coordinates per entry. Each dictionary occupies 1,024 bytes. How many can he afford?

| Layout | Codes | Other bytes | Total bytes |
| --- | ---: | ---: | ---: |
| One code per weight | 2,097,152 | 131,072 | 2,228,224 |
| Two planes | 2,097,152 | 131,072 | 2,228,224 |
| One code per pair | 2,097,152 | 131,072 | 2,228,224 |

The leftover 131,072 bytes buy 128 dictionaries. Give one to every eight consecutive rows. The reader can tell which dictionary to use from the row number alone. No extra index or scale is needed.

All three files spend four bits per weight on codes. One allows sixteen equally spaced values within a group. One gives at most nine sums. One can select any of 256 learned pairs. A file size alone tells us surprisingly little about the mistakes a layer can make.

## What the file leaves out

The projection fits the budget. Now the device insists that every group of the two-plane layout begin at a multiple of 16 bytes. What should the loader do?

A straightforward implementation puts twelve empty bytes after each 68-byte group. Each record now occupies 80 bytes. The loaded array takes 2,621,440 bytes. That is 393,216 bytes more than the file.

Another implementation separates the symbols from the scales. It stores all 64-byte symbol blocks in one array and all four-byte scale pairs in another. If the device only requires aligned starts for symbol blocks and accepts four-byte alignment for the pairs, no gaps are needed.

Both readers can recover exactly the same weights. One might still be faster if it brings the right scales and symbols together with less work. We will follow those reads in Chapter 13.

For now, leave the loaded weights alone. Start a conversation with the model. Type a sentence, then a paragraph, then a page. You have changed none of the weights. Why does the model keep asking for more memory?

### Reading note

The two-plane calculation follows the fields in [PTQTP, version 3, Eq. 16](https://arxiv.org/html/2509.16989v3). The byte order, alignment exercise and three equal budgets are constructed examples. The larger [round-trip program](../../research_opportunities/storage/round_trip.py) writes and verifies the two-plane projection.

## Problems

**1. Catch a bad byte.** Replace A4 with A7. What happens to the sum test? Which check should the reader run before it computes a single output?

**2. A cheaper block.** Pack four independent pairs of ternary symbols into one fixed-width integer. How many bits are needed? If the writer pads each block to a whole number of bytes, what does the saving become?

**3. The last group.** A row has 130 weights. Keep at most 128 per group. Allocate whole bytes to each plane, store both scales in each group and start every plane on a byte boundary. Compare a short last group with a last group padded to 128 weights. Ignore the row length field.

**4. More dictionaries.** Give each row its own 256-entry dictionary. Keep the pair codes fixed. What is the total file size? How many bits per original weight does that buy? What if a dictionary changes only once every sixteen rows?

**5. A test that can still pass.** Is there a single-position input on which the mistaken decoder gives the correct answer for the opening file? Can passing even seven single-position tests certify an arbitrary eight-weight row?

### A small experiment

Run `python file.py`. The [program](file.py) reconstructs both readings of the same file. Change the second scale from ¼ to 1 by replacing the last byte 34 with 3C. Predict the new first weight and the sum before you run it again.

## Solutions

**1.** A7 ends in binary 11. The first code is 3, which has no meaning in this layout. Reject the file before scoring it. A reader that simply subtracts 1 would silently invent a fourth symbol.

**2.** The block has 9⁴ = 6,561 settings. Twelve bits provide 4,096 settings and thirteen provide 8,192. A thirteen-bit block saves three bits over four ordinary four-bit slots. Rounding up to two bytes gives all three back.

**3.** The first group takes 68 bytes. The short last group uses one byte in each plane plus four bytes of scales. The row needs 74 bytes. A full padded second group brings it to 136 bytes. The padding codes have to be valid, and the reader needs to know where the real row ends.

**4.** One dictionary per row costs 1,048,576 bytes beyond the 2,097,152 bytes of codes. The result is 3,145,728 bytes, or 6 bits per weight. One dictionary per sixteen rows gives 64 dictionaries. The file takes 2,162,688 bytes, or 4.125 bits per weight.

**5.** No single position works for this file. In each four-weight block the first and fourth values differ, as do the middle two. Seven positions would leave a possible mistake in the eighth. If all eight weights are known to be a permutation of the original row, seven correct entries would force the last one too.

**Experiment.** The first weight becomes −1 + 1 = 0. The symbols in the first plane sum to 1 and those in the second sum to zero. The overall sum is still 1. Now the same test has missed an entirely different error.

[Back to the book plan](README.md)
