# Floating point and microscaling

A floating-point number carries its own scale in its exponent. Why do low-precision matrix multiplications need another scale outside the number? Consider what happens when a layer produces both $0.001$ and $1000$.

## Core

### Where the representable numbers lie

For a normal number with sign bit $b$, exponent field $e$, bias $B$ and $p$ fraction bits holding integer $f$, the decoded value is

$$x=(-1)^b\,2^{e-B}(1+f/2^p).$$

The gap between neighbors doubles at each power of two. In $[1,2)$ the gap in FP16 is $2^{-10}$, while in BF16 it is $2^{-7}$. At 1024 those gaps become 1 and 8. An increment of 2 changes an FP16 accumulator holding 1024. The same increment disappears in BF16 under round-to-nearest.

With exponent field zero, the leading one disappears. Subnormal values use $2^{1-B}f/2^p$. Their spacing stays constant all the way to zero. The relative error can reach 100% for small nonzero inputs.

| Format | Exponent bits | Fraction bits | Smallest positive normal | Step above 1 |
| --- | --- | --- | --- | --- |
| FP16 | 5 | 10 | $2^{-14}$ | $1/1024$ |
| BF16 | 8 | 7 | $2^{-126}$ | $1/128$ |

An ordinary conversion rounds each entry independently. This gives a useful baseline. Run a layer with inputs and weights rounded to the proposed format, keep the accumulator wide, then change the accumulator separately. That isolates two different causes of error.

### A scale for the whole tensor

Suppose the largest finite value of the destination format is $M$. Choose a positive **dequantization scale** $s$ that takes the largest magnitude in a tensor to $M$. Store low-precision values $u_i$ and reconstruct by multiplying.

$$s=\max_i |x_i|/M,\qquad u_i=\mathrm{cast}(x_i/s),\qquad \hat x_i=su_i.$$

Use $s=1$ for an all-zero tensor. Perform the reduction and division in a wider type. This prescription assumes finite inputs. A NaN in the maximum can damage every entry. A reciprocal scale used for multiplication during encoding must be inverted when decoding.

A power-of-two change of scale leaves relative rounding almost unchanged for numbers that stay normal and in range. It moves the limits on the smallest and largest magnitudes. If the smallest positive value is $m$, then any $|x_i|<sm/2$ rounds to zero. A single large observation can erase small entries elsewhere in the tensor.

Suppose $M=6$ and $m=0.5$. With maximum magnitude 12, the scale is 2. Inputs $0.4$ and $0.8$ reconstruct as 0 and 1. Put those two inputs in a smaller block that also contains 1.5 and no larger value. The scale becomes $0.25$, so the smallest positive reconstruction falls to $0.125$. This is the reason for grouping even when every element already has an exponent.

## Methods

### FP8 and the trade between range and precision

[FP8 Formats for Deep Learning, Table 1](https://arxiv.org/pdf/2209.05433#page=3) describes two ways to divide seven bits between the exponent and fraction. The remaining bit holds the sign. The exact special-value convention matters.

| Encoding | Largest finite | Smallest normal | Smallest positive | Step above 1 |
| --- | --- | --- | --- | --- |
| E4M3 | 448 | $2^{-6}$ | $2^{-9}$ | $1/8$ |
| E5M2 | 57,344 | $2^{-14}$ | $2^{-16}$ | $1/4$ |

E4M3 here reclaims most of the all-ones exponent field for finite numbers. A fraction of seven with that exponent denotes NaN. There is no infinity. E5M2 retains infinities. Specify saturation on conversion separately. A finite input outside the range can yield different results across casting routines.

Return to $0.001$ and $1000$. A saturating E4M3 cast sends 1000 to 448. Scaling the tensor by $s=1000/448$ fixes the large value, but the threshold for rounding to zero rises to about $0.00218$. E5M2 represents both magnitudes with nonzero finite values, at the price of twice the gap near one.

The FP8 paper proposes using the extra fraction bit for forward operands and the extra exponent bits for gradients. Check that choice by recording overflow, underflow and the output error of each product separately. A count of zeros needs a reference. Many activations may already be zero before conversion.

### MXFP4 and shared exponents

The E2M1 element has just eight nonnegative magnitudes.

$$0,\quad 0.5,\quad 1,\quad 1.5,\quad 2,\quad 3,\quad 4,\quad 6.$$

MXFP4 adds one E8M0 scale to each block of 32 elements. Ordinary finite scales are powers of two. Ignoring padding, a block consumes $32\cdot4+8=136$ bits, or 4.25 bits per element. The stored format permits more than one rule for selecting that scale.

[Microscaling Data Formats, Algorithm 1](https://arxiv.org/pdf/2310.10537#page=3) takes the exponent of the block maximum $a$ and subtracts the largest normal element exponent, 2 for E2M1. For $a>0$ away from the scale limits,

$$s=2^{\lfloor\log_2 a\rfloor-2}.$$

At $a=7$ this gives $s=1$. The top entry saturates to 6. Choosing $s=2$ would avoid overflow, yet double the gap around zero. In a block containing one 7 and thirty-one entries of 0.5, the first choice incurs squared error 1. The second incurs $1+31/4$ under either nearest tie choice.

At $a=8$, the rule jumps to 2. The change affects all thirty-one neighbors even though none changed. Count these boundary crossings when comparing inputs that differ slightly across calibration runs. They can account for abrupt changes in reconstructed values.

### NVFP4 and the price of a more precise scale

[NVFP4](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/) keeps E2M1 elements, reduces the block length to 16 and encodes each block scale in E4M3. A shared FP32 factor $t$ stretches the range of those scales. For $N$ elements in full blocks, the cost is $4.5+32/N$ bits per element.

One simple encoder sets $t=\max|x|/(448\cdot6)$ for a nonzero tensor. Given block maximum $a_g$, evaluate

$$b_g=\mathrm{E4M3}\left(\frac{a_g}{6t}\right),\quad u_i=\mathrm{E2M1}\left(\frac{x_i}{tb_g}\right),\quad \hat x_i=tb_g u_i.$$

Handle a zero $b_g$ explicitly. Zeroing that block and forcing its scale to the smallest positive value are different policies. Encode with the rounded block scale. Using the unrounded value for the division silently makes the decoder solve a different problem.

For matrix products the scales move inside the reduction. If both operands have matching groups, a dot product becomes

$$\hat w^\top\hat x=t_w t_x\sum_g b^w_g b^x_g\sum_{i\in g}u^w_i u^x_i.$$

The inner sum can run on low-precision operands. The scale product applies to each partial sum. Transposing a stored matrix may regroup its elements. Check whether the second operation needs another conversion and whether both copies must remain resident.

### MR-GPTQ and H-Scale change different decisions

A shared scale gives two opportunities for improvement. Change the entries that must live together, or search for a better scale for the existing entries.

[MR-GPTQ, Sections 3–4](https://arxiv.org/pdf/2509.23202v3#page=4) studies how rotations interact with both formats. An orthogonal transform within a group preserves its squared norm while redistributing its largest entries. A matching transform on the other operand preserves the original dot product. The paper combines small rotations with error compensation and format-specific scale selection. Its comparisons give a reason to test rotation separately for each scale format. Changing the distribution of a block can help one scaling rule and hurt another.

[H-Scale](https://arxiv.org/pdf/2608.28113v1#page=3) takes a different approach. Within a weight group, approximate the importance of coordinate $i$ by its mean squared input $h_i$. For a fixed tensor factor $t$, score candidate stored scales $b$ by

$$J(b)=\sum_i h_i\left(w_i-tb\,\mathrm{E2M1}(w_i/(tb))\right)^2.$$

For a small exercise, try just the rounded scale and its two representable neighbors in place of the paper’s wider search. Recompute the element codes for each. This objective ignores correlations between coordinates. If two columns receive almost identical inputs, their residuals may cancel. A scale that weakens that cancellation can win the diagonal score and lose on actual layer output. Replay the finalists on a separate activation sample to find out.

## Future work

### Can a scale choice survive a change of input?

A layer gets calibrated on short text and deployed on longer prompts. Many activation blocks now straddle a power-of-two boundary. A small change in the maximum can move every entry onto a different grid. How much of the increase in error comes from these discontinuities?

The tempting experiment is to compare MXFP4 and NVFP4 end to end. That changes block size, representable scales and often the kernel. Instead, take the same stored high-precision activation blocks and compute both the usual scale and the adjacent power of two. Save the two resulting output contributions. For each block record distance in log magnitude to the nearest boundary and the error difference between those alternatives.

A useful control shifts the boundary without increasing the bits. Choose one global fractional offset in the rounding rule on development prompts. Keep the scale values themselves legal powers of two. If the error peak moves with the boundary as the offset sweeps, the rule is implicated. If it stays attached to a small set of channels, those channels are better candidates for separate treatment.

Repeat the sweep with a new domain, fixed group layout and identical weights. The offset is a useful remedy only if its advantage survives without refitting. The diagnosis can still be valuable if the remedy fails. A concentration of error near unstable boundaries suggests spending a second candidate evaluation only on those blocks. Time the test for instability along with the second conversion.

### How much joint search is worth doing?

In NVFP4 a tensor factor ties every block together. Once it is fixed, changing one block scale costs nothing elsewhere under a separable objective. Changing the tensor factor can shift thousands of scale roundings. This makes a cheap local search a poor instrument for answering whether a layer has reached the limit of its format.

For a small projection, enumerate a dense sweep of tensor factors around the maximum-based choice. For each one, independently score every positive finite E4M3 block scale with the diagonal objective. This yields an exact block optimum for each sampled factor. It supplies a reference for cheaper searches on the same grid of tensor factors. It gives no guarantee about the global minimum of layer error.

Compare two equal-cost approximations. Spend extra evaluations on local scale neighbors at one tensor factor, or spread them over a handful of factors using fewer neighbors. Record how much of the diagonal gap each closes. Then measure full output error and held-out loss with all other layers fixed. A reversed ranking would localize the problem to the proxy.

There is a useful symmetry check. Doubling the tensor factor and halving every block scale leaves the reconstruction unchanged wherever the new scales are exactly representable. Track how many blocks violate that condition near the ends of the exponent range. A search that repeatedly evaluates equivalent factorizations overstates the effective diversity of its candidates.
