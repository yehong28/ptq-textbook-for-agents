# Quantization workbook

*From one byte to the cost of a correct answer*

[Current book outlines](../README.md) · [Workbook PDF](../../../output/pdf/quantization-workbook.pdf) · [Workbook EPUB](../../../output/epub/quantization-workbook.epub) · [Download the labs](../../../output/quantization-labs.zip) · [Try the first byte](one-byte.html) · [Start reading](one-byte.md)

Suppose you could change one bit in a language model. You know exactly which weight it would change, and you can prove that the weight would be farther from its original value. What else would you need to know before deciding whether to make the change?

Quantization gives us a limited set of numbers to work with. We’ll follow the consequences of that choice from a single multiplication to a running service. Along the way you’ll learn to choose a format, fit it to a trained model and test whether it saves enough time or memory to justify what it changes.

This companion workbook starts with arithmetic. From Chapter 3 onward, it helps to know vectors, matrix multiplication and averages. We will meet the parts of a transformer as we need them. The experiments run on a laptop.

## Contents

### I. One row of weights

**[1. Which byte should we keep?](one-byte.md)** Four weights fit in a single byte. Change one bit and a weight gets worse, yet the layer can get better. Decide which byte to send, then prove whether a third choice could beat both.

**[2. Where should the levels go?](levels.md)** Store the four numbers (1, 1, 1, 4). Make 4 exact, then let it shrink to 3.75. Fit a shared step, locate zero and count what it costs to give half the row a scale of its own.

**[3. What did the sample miss?](sample.md)** Two compressed rows agree on every input we collected. Find an input that separates them. Build the matrix that records which directions the sample tested and use it to explain the tie.

### II. Fitting a network

**[4. Can the next weight repair the first?](repair.md)** Round one of two correlated contributions, then adjust the other. Try both orders. The gap between the best repair and the best pair of codes explains the appeal and the limits of a greedy algorithm.

**[5. Which output should a layer copy?](target.md)** A three-layer network turns 1 into 4. Improve the middle answer and suddenly the final 4 is out of reach. Follow the original and compressed inputs side by side to choose a target for a whole block.

**[6. When is it worth training again?](training.md)** Give two copies of a model the same starting weights. Let one adjust its rounding choices and the other update its weights during quantized forward passes. Account for what each learned from the data and what each run cost.

### III. Changing the representation

**[7. Who pays for an outlier?](outlier.md)** A single large activation widens the spacing for a whole group. Halve that input and double the matching weights. The full-precision answer survives. Find which side of the multiplication now loses more to rounding.

**[8. Can a rotation help?](rotation.md)** Rotate a two-dimensional vector so its largest coordinate shrinks. Undo the rotation on the other side of a dot product. Trace the same change through a residual connection to see where a second path constrains the choice.

**[9. What can one code stand for?](dictionary.md)** Use a byte to select a pair of weights from a dictionary. Refit the dictionary to the values seen on the first pass. Changing the first rounded weight changes the value we round next. Can the new dictionary still win?

**[10. Where would you spend one more bit?](allocation.md)** Give two layers different sizes and different sensitivities. Predict which upgrade buys more accuracy per byte. Test the prediction by actually swapping the layers, then check whether the two gains add.

### IV. What runs on the device

**[11. What did we actually store?](file.md)** Open a file and decode eight bytes by hand. Then fit three layouts into exactly 2,228,224 bytes apiece. Count every scale, offset and dictionary entry before comparing what the layouts can represent.

**[12. What grows with the prompt?](cache.md)** Follow a key and a value from the moment attention writes them until later tokens read them back. Stop just before and just after the cache compresses a group. Count the entries still waiting in full precision.

**[13. When does a smaller layer run faster?](speed.md)** Follow a weight from memory into a multiply. Compare unpacking it on the spot with writing an intermediate array. Change the batch size until reading the weights stops setting the pace.

### V. Deciding what worked

**[14. Was it the calibration data?](calibration.md)** Fit twice on exactly the same vectors. Give each token equal weight, then each document. Change the mix of documents used for scoring and find out when the apparent winner changes.

**[15. Did the model get better?](evaluation.md)** Two evaluators read the same passage and score different words. Reconstruct their denominators. Then compare two models on the same questions and find the failures hidden by equal average accuracy.

**[16. How fast is a correct answer?](answer.md)** The faster model writes longer answers and gets fewer of them right. Work out how fast it must run to finish sooner, then how fast it must run to spend less time per success. Make a deployment recommendation.

### Project and reference

- **[A language model in 243 bytes](project.md)** trains a character predictor on this book and tests two different ways of storing it.
- **[A field guide to number formats](guide.md)** reads the same four bits as four different numbers.
- **[From one row to a general layer](derivations.md)** derives the constrained update, explains the triangular factorization and proves a bound for transferring calibration error.

## Working with the labs

Open [the byte experiment](one-byte.html) in a browser. Change the mix of inputs until the two bytes tie. Write down what you expect to happen if you add one more input of either kind, then test your prediction.

The [lab bundle](../../../output/quantization-labs.zip) contains a Python program for each chapter, the final project, its text data and the browser experiment. Extract the folder and run the commands below from inside it with Python 3.10 or newer. All programs use the standard library and work offline.

```sh
python one_byte.py
python check_examples.py
python project.py
```

The first program searches all 256 bytes. The second checks the original answers for all 16 chapters. The last trains a character predictor on passages from the workbook and compares two ways to store it in 243 bytes. Keep the `corpus` folder beside `project.py`.

For the mathematics, implementation choices and research questions behind these exercises, see the [main technical book](../book/README.md).
