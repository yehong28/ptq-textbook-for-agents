# From one row to a general layer

Chapter 4 left a question open. After a hundred rounding decisions, why can the next repair use a matrix computed before we wrote the first code? The answer rests on a property we can check after every step.

## What survives a repair

Put *n* input columns of length *d* in a matrix *X*. Let *W* contain the original weights of a linear layer and *U* its current weights. Some entries of *U* may already be fixed. For each row *e* of W − U, Chapter 3 gives the contribution to the loss.

> H = XXᵀ / n     and     L(e) = e H eᵀ

Sum these contributions over the output rows. This gives the mean over inputs of the squared length of the output error. With separate constraints on each row, we can minimize one contribution at a time. A shared scale still being fitted across rows would couple those choices.

Start with *H* positive definite. Let *F* contain the coordinates still free to move. Suppose the current row minimizes the loss over those real coordinates. Add a row *δ* to the weights, with zeros outside *F*. The error becomes *e* − *δ*, so

> L(e − δ) − L(e) = −2δ H eᵀ + δ H δᵀ.

The linear term vanishes for every such move. Otherwise a small step in one direction would lower the loss. Equivalently, H eᵀ is zero on *F*. This holds initially because *U* = *W*. We will show that the repair restores the property on the smaller set of free coordinates.

## The cost of fixing one coordinate

Restrict *H* to its rows and columns in *F*. Call this smaller matrix *K*. From here on, write *δ* for just the free entries of the move. Bring the coordinate we want to fix to the front. Let *f* be the column (1, 0, …, 0)ᵀ in this order.

Write *r* for the current first weight minus the value we will store. To lower the weight by *r*, we need δf = −r. Our problem is to minimize δ K δᵀ subject to that one constraint.

Take A = K⁻¹ and let a = fᵀ A f, its first diagonal entry. Try the following move.

> δ₀ = −(r / a) fᵀ A

It passes two tests. First, δ₀ f = −r. Second, δ₀ K = −(r / a) fᵀ. The latter row vanishes everywhere except the coordinate just fixed.

Every other feasible move has the form δ₀ + *z* with *zf* = 0. Expand its cost. The cross term vanishes because δ₀ K zᵀ is proportional to *zf*.

> (δ₀ + z) K (δ₀ + z)ᵀ = r² / a + z K zᵀ

Positive definiteness makes δ₀ the unique minimizer. It also gives the induction we wanted. Subtracting H δ₀ᵀ from H eᵀ, with the move extended by zeros, leaves zero on every coordinate still free. The next decision starts from another continuous minimum.

For a fixed coordinate, *a* is the same for every code. So the nearest legal value minimizes the immediate cost r² / a. This statement leaves the remaining weights free to take any real values. Their eventual codes can reverse the ranking.

## Which inverse comes next?

Split off the first coordinate in both *K* and its inverse *A*. Each entry of this table gives one block. Here *b* and *v* are columns.

| Matrix | Top left | Top right | Bottom left | Bottom right |
| --- | ---: | ---: | ---: | ---: |
| K | h | bᵀ | b | C |
| A | a | vᵀ | v | B |

The bottom two blocks of KA = I give

> ba + Cv = 0     and     bvᵀ + CB = I.

The first equation gives v / a = −C⁻¹b. Substitute this into the move on the previous page. The remaining weights receive an addition of r bᵀC⁻¹.

Here is the prediction rule from Chapter 4. The coefficients for predicting the first input from the remaining inputs solve Cβ = b. Each remaining weight receives its prediction coefficient times the shortfall.

The top left block gives ha + bᵀv = 1. Divide by *a* to get 1/a = h − bᵀβ. This is the mean squared prediction error. Expand the square to obtain h − 2bᵀβ + βᵀCβ and use Cβ = b. A large shortfall can cost little when the input is predictable.

After fixing the first coordinate we need C⁻¹. Subtract the first block equation multiplied on the right by vᵀ / a from the second. The terms with *b* cancel.

> C(B − vvᵀ / a) = I     so     C⁻¹ = B − vvᵀ / a.

This is the **Schur complement** of *a* in *A*. Simply deleting the first row and column of *A* would leave *B*. In Chapter 4, h = C = 1 and b = 0.8. Here B = a = 25/9 and v = −20/9. Deletion alone leaves 25/9. The subtraction gives 1, exactly the inverse of the remaining block.

## Why one triangle is enough

Factor A = TᵀT with *T* upper triangular and positive on its diagonal. Let its first row be (t, uᵀ), with *u* a column. Call the triangle left after deleting this row and the first column *S*. Multiply out TᵀT.

> a = t²     v = tu     B = uuᵀ + SᵀS

Two useful results fall out at once. First, the leading row of *A* divided by *a* is (1, uᵀ / t). We get the same row by dividing the first row of *T* by *t*. Subtract *r* times that row from the current weights.

Second, the subtraction needed for the next inverse has already happened inside the factorization.

> C⁻¹ = B − vvᵀ / a = SᵀS

Start with the triangle for H⁻¹ in the chosen order. Continue down it, taking one smaller triangle at a time. Every output row using the same input matrix and column order can share it. Each row supplies its own shortfalls as it goes.

The cost added at each step is (r / t)². These costs telescope to the final row loss because the initial loss was zero. For the left-first route in Chapter 4, the diagonal entries are 5/3 and 1. The shortfalls are 0.44 and 0.772 − 1.

> (0.44 / (5/3))² + (−0.228 / 1)² = 0.12168

This checks the entire sequence against the direct output calculation. Using the original second weight 0.42 in the last term would count a different decision.

## Damping has units

If the sample misses a direction, *H* can be singular. Replacing *H* by H + λI for λ greater than zero makes the factorization possible. Repeat the proof with this matrix. The sum of the step costs now equals

> e H eᵀ + λ e eᵀ.

The second term charges for changing the weights. To recover plain output error, subtract that charge using the final difference from the original row.

Check the first repair in Chapter 4 with λ = 0.10. The prediction coefficient falls to 0.8 / 1.1. The temporary row becomes (0, 0.74), and its error row is (0.44, −0.32).

| Contribution | Value |
| --- | ---: |
| Mean squared output error | 0.07072 |
| Penalty, 0.10 × (0.44² + 0.32²) | 0.02960 |
| Cost of this constrained step | 0.10032 |

Suppose another implementation starts from the Hessian of the **sum** of squared output errors. Summing over *n* inputs multiplies our matrix by *n*. Differentiating twice contributes another factor of two. To obtain exactly the same repairs, use

> 2XXᵀ + 2nλI = 2n(H + λI).

For ten inputs, our 0.10 becomes 2. The normalized triangular rows stay unchanged and the quadratic costs in the new matrix units grow twentyfold. Choosing damping as a fixed fraction of the mean diagonal handles this rescaling automatically, provided the mean is positive. An all-zero sample needs a separate rule.

## How far can a calibration guarantee travel?

Return to the undamped moments. Let *H* describe calibration inputs and *G* the intended workload. Both matrices are positive semidefinite. When can one finite constant *k* guarantee the following inequality for every row *e*?

> e G eᵀ ≤ k e H eᵀ

Every vector killed by *H* must also be killed by *G*. Otherwise the right side can vanish while the left remains positive. For a positive semidefinite matrix, a zero quadratic form puts the vector in its nullspace, as expanding in an eigenbasis shows.

In finite dimensions this condition suffices. Both forms ignore the nullspace of *H*, so restrict them to its orthogonal complement. There *H* is positive definite. Let *R* be its symmetric positive square root and put *y* = R eᵀ. For a nonzero restricted row the ratio becomes

> (e G eᵀ) / (e H eᵀ) = (yᵀ R⁻¹ G R⁻¹ y) / (yᵀy).

In an orthonormal eigenbasis of R⁻¹ G R⁻¹ this is a weighted average of its eigenvalues. The largest is the sharp bound, attained along a corresponding eigenvector. If both forms vanish everywhere, take *k* = 0.

Give Chapter 3’s extra input *h* a positive calibration share *p*. Let the workload consist entirely of *h*. Then *k* = 1/p suffices because calibration includes that fraction of the target loss. The difference between B and C vanishes on all the old inputs and attains 1/p exactly.

We can sum the bound over rows. It controls squared layer error under the specified moments. A task score needs its own test.

[Back to the book plan](README.md)
