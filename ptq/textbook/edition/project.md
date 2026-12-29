# A language model in 243 bytes

Open any page of this book and cover the right half of a line. The last letter you can see is *t*. Which character do you expect to come next?

We’ll teach a language model to make that guess. Then we’ll give it 243 bytes to remember what it learned. Every number it uses to predict the next character will have to fit.

## The book as a dataset

Unpack the companion files and run `python project.py`. You need Python 3.10 or newer and no additional packages. The program reads three plain text files in the accompanying `corpus` folder.

| Text from the manuscript | Job | Transitions |
| --- | --- | ---: |
| Chapters 1 to 10 | Learn the original model | 57,007 |
| Chapters 11 to 13 | Fit the scales | 17,004 |
| Chapters 14 to 16 | Score the exported weights | 22,121 |

The files preserve a snapshot of the prose during editing. We kept lowercase letters and spaces. Each paragraph starts a fresh sequence. The word *that* gives three transitions, *t* to *h*, *h* to *a*, and *a* to *t*. We never ask the model to predict the first character of a paragraph.

All three files share an authorial voice, a subject and much of their vocabulary. The last file gives us new passages from the same book. A claim about chat messages or source code would need a different test.

## Learn a table with 729 weights

There are 27 characters, a space followed by the letters a through z. Our **bigram model** remembers only the preceding character. Count how often each character follows each other character in the training text.

The letter *t* has a successor 4,992 times. In 1,624 cases the next letter is *h*. A reasonable first guess for its probability is 1,624 / 4,992.

What if we never saw a particular pair? A zero probability would cost infinitely many bits the first time the pair appeared in the test. Give every possibility one extra count. Our revised probability of *h* after *t* is

> (1,624 + 1) / (4,992 + 27) ≈ 0.3238.

Write down the natural log of each count after adding one. Put the previous character along the columns and the possible next character along the rows. We have a 27 by 27 matrix of weights.

Feed it a vector of zeros with a 1 at position *t*. Multiplication selects that column. Chapter 12’s softmax exponentiates the entries and divides by their sum. The exponentials undo the logarithms and recover our counts.

To store the original model, round each log count to the nearest binary16 value. That costs 27 × 27 × 2 = 1,458 bytes. After that rounding the probability of *h* after *t* is about 0.3240. We have a real, if rather forgetful, language model.

## Write a row you can read back

Give the model two bits per weight. Each log count is nonnegative. Set the zero point to zero, so the four levels are 0, *s*, *2s* and *3s*. For our first attempt, the **fixed rule**, take the largest weight in each row and divide by three. Round the resulting step to binary16 before assigning any codes.

There are 27 weights in a row. Six bytes take care of 24. A seventh holds the last three, leaving the top two bits empty. Add two bytes for the step.

> 27 rows × (7 bytes of codes + 2 bytes of step) = 243 bytes

The alphabet, dimensions and decoding rule are shared with the reader. We are counting the exported weights. The Python program and the memory it uses to unpack them are outside that budget.

Here is the row that predicts *h* under the fixed rule.

> 82    80    00    00    80    83    00    EE    40

Count from zero. The space is column 0 and *t* is column 20. Four codes occupy each byte, so we need byte 5, the sixth byte. It is hexadecimal 83. The first code occupies the low two bits. Its value is 3.

The last two bytes store 2.46484375 with the low byte first. We recover 3 × 2.46484375 = 7.39453125. Keep an eye on that number.

## Spend the same bytes differently

Look at the column for *t* under the two-bit fixed rule. The weight for *h* survived perfectly. Yet the model now predicts a space. How can that happen?

| Next character | Original score | Fixed rule | Fitted rule |
| --- | ---: | ---: | ---: |
| h | 7.3945 | 7.3945 | 7.3945 |
| Space | 7.1133 | 7.8809 | 7.0137 |

Each row gets a different scale. A weight in the space row rounded up and overtook *h*. To change the prediction we can leave the *h* row alone.

![The score for h stays fixed. A rounded space passes it under the fixed rule and falls below it after fitting.](letters.svg)

Here is the **fitted rule**. For each row, try 100%, 99%, 98% and so on down to 50% of its largest weight as the nominal top level. Divide by three and round that step to binary16. Round and clip all 27 codes. Score the result on the calibration inputs. Keep the step with the smallest squared output error, favoring the first in a tie.

Only one input position is active at a time. That makes the matrix *H* from Chapter 3 diagonal. Its entry for *t* is the fraction of calibration transitions that begin with *t*. We can score the entire calibration set by multiplying each squared weight error by its input count and adding.

The fixed rule is the first candidate we try. Could the fitted rule ever raise this calibration error? What about the loss on the next character?

## Read the score sheet twice

The fitted rule changes 22 of the 27 row records. For each calibration input, sum the squared changes in its 27 original scores. Average those sums. The error falls from 7.4849 to 5.4576. Keeping the original candidate in the search guaranteed that it could only improve or tie.

Now score the 22,121 held-out transitions. Perplexity uses the probability of the character that actually came next. A hit means the highest-probability character was right, taking the earlier entry in the alphabet to break a tie.

| Model | Bytes | Test perplexity | Hits |
| --- | ---: | ---: | ---: |
| Original | 1,458 | 10.4124 | 6,214 |
| Fixed rule | 243 | 12.1459 | 5,806 |
| Fitted rule | 243 | 12.0056 | 5,248 |

The fitted rule assigns better probabilities by the perplexity measure and loses 558 correct first guesses. We can locate much of the difference.

| After | Fixed guess | Hits | Fitted guess | Hits |
| --- | --- | ---: | --- | ---: |
| t | Space | 368 | h | 575 |
| h | e | 481 | a | 121 |
| Space | t | 731 | a | 413 |

We got the first puzzle right. We gained 207 hits after *t*. But we gave up 360 after *h* and 318 after a space. Try covering the first table. Would the second one alone have told you which model gave the better probabilities?

## Your turn to ship a model

If the product shows one suggested character, I would take the fixed rule under the 243-byte limit. If it uses the whole probability distribution to encode text, I would take the fitted rule. Both decisions rely on new text resembling this sample. We now need another sample to estimate the performance of whichever choice we made.

To write and read back the fitted model, run `python project.py --export .` once from an unpacked copy of the lab. The program creates `letters.bin` in that directory and refuses to overwrite it. It checks the recovered weights against the in-memory decoding.

### Three ways to extend the experiment

**Change the score.** Split the calibration text by paragraph. Fit several versions on the first part. Use the second part to choose which one to deploy for a single suggestion. Freeze the rule before opening a fresh test file.

**Change the file.** Save one step per input character instead of one per output character. You will need to pack columns. Before running anything, predict what a common increasing rounding rule can do to the ordering of scores within one column. Decide how ties will be handled.

**Change the reader.** Write a second decoder that extracts just the 27 weights needed after one letter. How many distinct bytes must it read in the row layout? How many in the column layout? Check both readers on all 27 inputs.

Hand someone else your file, the decoding convention and one result you promise they can reproduce. Ask them to choose the input.

[Back to the book plan](README.md)
