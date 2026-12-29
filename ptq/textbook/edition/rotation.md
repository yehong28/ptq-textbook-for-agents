# Can a rotation help?

Draw an arrow from the origin to (9, 1). Its tip sits close to the horizontal axis. Turn the arrow until it points almost halfway between the two axes. Both coordinates are now smaller than 9. Could we use that trick on the numbers going into our layer?

## A turn we can do by hand

The arrow has kept its length. To make the arithmetic convenient, choose an angle from a right triangle with sides 3, 4 and 5. Our rotation *R* sends a horizontal unit arrow to (4/5, 3/5). It sends a vertical one to (−3/5, 4/5).

![The original arrow (9, 1) and its rotation (6.6, 6.2) have the same length. The rotated arrow fits inside a smaller square.](rotation.svg)

Build any input from those two arrows. Take *a* copies of the first and *b* copies of the second. After turning, their sum is

> R(a, b) = ((4a − 3b) / 5, (3a + 4b) / 5).

Apply this to the numbers from Chapter 7.

| Vector | Before | After | Squared length |
| --- | --- | --- | ---: |
| Input | (9, 1) | (6.6, 6.2) | 82 |
| First weight row | (1, 3) | (−1, 3) | 10 |

Check the dot product. Before, we got 9 + 3 = 12. Now we get −6.6 + 18.6 = 12.

We managed to shrink the largest input without making the largest weight in this row any bigger. Let’s see what survived rounding.

## A good turn for one row

Keep the seven levels from Chapter 7. The step for each vector is its largest magnitude divided by three. The new input step is 6.6 / 3 = 2.2. The second coordinate, 6.2, rounds to 6.6.

| Input | Rounded input | Rounded weights | Output |
| --- | --- | --- | ---: |
| Original | (9, 0) | (1, 3) | 9 |
| Rotated | (6.6, 6.6) | (−1, 3) | 13.2 |

The miss shrank from 3 to 1.2. How did the second row fare?

The original weights (5, 9) turn into (−1.4, 10.2). Before rounding, check that −1.4 × 6.6 + 10.2 × 6.2 still gives 54. Now use a weight step of 3.4. The first weight disappears.

> Rounded output = 0 × 6.6 + 10.2 × 6.6 = 67.32

That row used to give 54 exactly. We made the pair of inputs much easier to represent. We also created a pair of weights with an awkward small entry next to a very large one.

When someone shows you that a rotation brought the tallest peak down, ask to see what happened to the weights that read it. The same turn acts on both.

## How small could the peak get?

Try to turn our original input until both coordinates are at most 6 in magnitude. The largest possible squared length would be 6² + 6² = 72. We need 82. No angle can do it.

In fact the best split puts exactly 41 units of squared length on each axis. The smallest possible peak is √41, about 6.40. We got close with 6.6.

For a vector with *d* coordinates, call the largest magnitude *m*. The sum of the squares is at most *d* times *m*². Rearranging gives a useful limit.

> Largest magnitude ≥ length / √d

There is a simple way to reach that limit for an input concentrated entirely in one coordinate. In two dimensions use a sum and a difference, scaled to preserve length.

> F(a, b) = ((a + b) / √2, (a − b) / √2)

This **Hadamard transform** takes (8, 0) to (8/√2, 8/√2). Apply it again and it takes those equal entries straight back to (8, 0). Add the squares of the two outputs and the terms involving *ab* cancel. We get *a*² + *b*², just as we started.

The same operation can flatten one vector and concentrate another. If an entire token has unusually large length, turning it cannot change that length. What we can change is how much of it falls on any one coordinate.

## Where the inverse went

On the first page we turned the input and the weight in what looked like the same direction. Why didn’t we have to turn one of them back?

Write an input as a column *x* and a weight as a row *w*. To turn the coordinates of that row as we did in the table, multiply it on the right by the transpose of the rotation. The new dot product is

> (wRᵀ)(Rx) = w(RᵀR)x = wx.

The columns of *R* have length one and dot product zero. That makes RᵀR the identity. For any square matrix with this property, the transpose **is** the inverse. Such a matrix is called orthogonal. Rotations and our normalized Hadamard transform both qualify.

Suppose a linear layer *A* writes a vector and the next linear layer *B* reads it. We can store RA in the first and B Rᵀ in the second. The intermediate vector arrives already turned. The next layer already knows how to read it.

For example, a first layer that produces (9t, t) would instead produce (6.6t, 6.2t). The row (1, 3) in the next layer becomes (−1, 3). For every value of *t*, the result is still 12t before rounding.

We have quietly assumed that every path from the first layer to the second runs through those two matrices. What if one path goes around them?

## The path around the block

In a **residual connection**, a block computes a change and adds it to a copy of its input. Let the incoming vector be (9, 1) and the change be (1, −1). The sum is (10, 0).

Turn the incoming vector. After adjusting the matrices inside the block, suppose we can still compute the original change. Should we add (1, −1) directly to (6.6, 6.2)?

The next layer expects to read the turned version of (10, 0). That is (8, 6). Check both options.

| Copied input | Change added | Result |
| --- | --- | --- |
| (6.6, 6.2) | (1, −1) | (7.6, 5.2) |
| (6.6, 6.2) | (1.4, −0.2) | (8, 6) |

We have to turn the change too. Addition works coordinate by coordinate, so the two paths must agree on what each coordinate means.

> Rx + Rf(x) = R(x + f(x))

Here *f* is the part of the block that computes the change. Its first matrix can undo the turn on the way in. Its last matrix can restore the turn on the way out. The copied input now needs no extra work.

This is why choosing a new angle independently inside every block can get expensive. The copy travels straight through. Changing its coordinates between blocks requires doing something to that path.

## A point where the turn must wait

Some operations treat positive and negative entries differently. Take the simplest example, a function that replaces each negative entry by zero. This is the rectified linear unit, or ReLU.

Start with (1, −1), the change from the last page. Try doing the turn and the rectification in both orders.

| Order | After first operation | After both |
| --- | --- | --- |
| Turn, then ReLU | (1.4, −0.2) | (1.4, 0) |
| ReLU, then turn | (1, 0) | (0.8, 0.6) |

The first order lets the −1 influence how much survives in the first coordinate. In the second order it has already disappeared by the time the coordinates mix.

Suppose we want a rotated vector immediately **after** ReLU, right where we intend to quantize it. Moving the rotation into the preceding weight matrix would put us on the wrong line of the table.

We can still get the vector we want. Run ReLU first. Apply the rotation to its output while the model is running. Fold the inverse into the following matrix. The full-precision answer is preserved, and we now have an extra operation to time.

There is a handy test for any proposed shortcut. Write down the two possible orders and try a vector with mixed signs. One disagreement rules the shortcut out. To use the shortcut on every input, we need a reason the two orders always agree.

## A normalization that lets the turn through

Many language models divide a vector by its root mean square, with a small positive constant added inside the square root. Ignoring the learned gains for a moment, this gives

> N(x) = x / √(mean of squared entries of x + ε).

Rotating *x* leaves the sum of squares and the number of entries unchanged. The divisor is a single number, identical before and after the turn. We can pull it through the matrix multiplication.

> N(Rx) = R N(x)

What about the learned part of **RMSNorm**? It multiplies each normalized coordinate by its own gain. Different gains need not pass through a rotation. If a linear layer reads the result, multiply each column of its weight matrix by the matching gain first. Do this for every reader. Now the normalization itself only divides by a shared number.

**QuaRot** uses this distinction. It folds a shared change of coordinates into the matrices around the residual stream. Inside the feed-forward block it also performs a Hadamard transform after a nonlinear gate, while the model runs.

We have been changing which axes the grid follows. Next we will change the grid itself. What could we represent if a single code chose both coordinates together?

### Reading note

See Ashkboos and colleagues, [QuaRot, p. 4, Eq. 3](https://arxiv.org/pdf/2404.00456v2#page=4) for normalization and [p. 5, Figure 3 and Stage 1b](https://arxiv.org/pdf/2404.00456v2#page=5) for the gate and the extra transform. The paper writes tokens as rows.

## Problems

**1. Turn back.** Use Rᵀ to recover the original input from (6.6, 6.2). Then apply it to the rounded vector (6.6, 6.6). Which original coordinate gained more from doing the rounding in turned coordinates?

**2. Count the peaks.** A vector has 64 coordinates and length 80. Could an orthogonal transform put every entry between −9 and 9? What would the absolute entries have to be if the largest were exactly 10?

**3. Follow a copied input.** The residual block receives (6.6, 6.2) and adds the unturned change (1, −1). Undo the rotation on the result. How far is each coordinate from the intended (10, 0)?

**4. Take a gain through a turn.** Multiply the first coordinate by 2 and leave the second untouched. On (1, 0), compare doing this before and after *R*. If the next layer computes 3 times the first coordinate plus 5 times the second, how should we edit its weights to absorb the gain before introducing a rotation?

**A small experiment.** Run `python rotation.py` from the folder containing the [companion program](rotation.py). It tries the original coordinates, the turn from this chapter and the reverse turn. Pick a winner first using the largest input coordinate, then using the sum of squared output errors across both rows. Would you choose the same one?

## Solutions

**1.** The reverse turn maps (a, b) to ((4a + 3b) / 5, (−3a + 4b) / 5). We recover (9, 1) from the original turned vector. From the rounded one we get (9.24, 1.32). Direct rounding gave (9, 0). The first coordinate used to be exact and now misses by 0.24. The second improves from a miss of 1 to a miss of 0.32.

**2.** The lower bound is 80/√64 = 10. At that bound, all 64 entries must have magnitude 10. Any smaller one would force at least one other entry above 10 to restore the squared length of 6,400.

**3.** The sum is (7.6, 5.2). Turning back gives (9.2, −0.4). The first entry is short by 0.8 and the second by 0.4. This error appeared before we rounded anything.

**4.** Double first and then turn to get (1.6, 1.2). Turn first and then double the first coordinate to get (1.6, 0.6). Absorb the gain by replacing the weight row (3, 5) with (6, 5). The input to this new row needs no separate gain.

**Experiment.** The forward turn has the smallest peak, 6.6. Its total squared error is 178.8624. The reverse turn has a peak of 7.8 and costs about 9.6985. The original pair wins at 9, despite having the largest peak.

Remove the second row. The reverse turn now wins with an output of about 11.27 against the target of 12. The best turn depends on which weights read the vector.

[Back to the book plan](README.md)
