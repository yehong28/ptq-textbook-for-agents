# AffineQuant · Learning a change of basis before rounding

Ma et al. · [AffineQuant: Affine Transformation Quantization for Large Language Models](https://proceedings.iclr.cc/paper_files/paper/2024/file/ddfb58b61e7213dfb9e06c695475b2bd-Paper-Conference.pdf) · ICLR 2024 · [OpenReview of2rhALq8l](https://openreview.net/forum?id=of2rhALq8l)

**Goal.** Starting with a frozen causal language model and calibration tokens, fit one decoder block at a time. Change the channels presented to each quantizer, learn the clipping endpoints, and minimize the change in the block output. Fold the fitted transforms, store the decoded quantized weights, and feed the finished block’s output to the next block. The released W4A4 forward also recomputes activation grids.

**Reading order.** [Inputs and recipes](#inputs-and-recipes) → [Block targets and parameters](#block-targets-and-parameters) → [Masked transforms](#masked-transforms) → [Quantization](#quantization) → [Decoder forward](#decoder-forward) → [Optimization and folding](#optimization-and-folding) → [Storage and inference](#storage-and-inference). The decoder forward is shared by the reference, the student and the folded model. Their switches and inputs differ.

**Sources.** [bytedance/AffineQuant](https://github.com/bytedance/AffineQuant/tree/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da) at local HEAD `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`. All paths below are relative to [this checkout](https://github.com/bytedance/AffineQuant/tree/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da) ([Apache 2.0](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/LICENSE)). Line numbers are one-based and inclusive. The paper account uses only the main body, checked against the [local extraction](https://openreview.net/pdf?id=of2rhALq8l) and the typeset equations on [p. 4](https://arxiv.org/pdf/2403.12544#page=4) and [pp. 5–6](https://proceedings.iclr.cc/paper_files/paper/2024/file/ddfb58b61e7213dfb9e06c695475b2bd-Paper-Conference.pdf#page=5). OpenReview’s PDF endpoint required browser verification. The ICLR proceedings PDF was readable. The main body gives equations and figures without a numbered algorithm listing.

**Notation.** Tokens are rows. The paper uses $X\in\mathbb R^{N\times d}$ and $W\in\mathbb R^{d\times m}$. A PyTorch linear stores $U=W^\top$ and evaluates $XU^\top+b$. A channel shift is broadcast over tokens. $H$ is the residual width, $h$ the head count, $D=H/h$ the head width, $S$ the sequence length and $B$ the batch size. $Q_n$ denotes a round-and-decode map. $Q,K,V$ without bit subscripts denote attention tensors. $\mathrm{W}n\mathrm{A}a$ specifies weight and activation bit widths. The two running cases are the Llama-2-7B W2A16 and W4A4 scripts. The other Llama and OPT launch choices are identified where they change the path.

## Inputs and recipes

### 1. Set the reconstruction objective

**Main body**

§3.1, Eqs. (2)–(4), p. 4. For one linear layer Eq. (2) minimizes $\|XW-XA^{-1}Q_n(AW)\|_F^2$ over $A$. Eq. (3) relates the same squared error to cross-entropy as motivation for the surrogate objective. For transformer block $i$, Eq. (4) instead fits both the basis and translation,

$$
\underset{A,\delta}{\operatorname{argmin}}\;
\left\| f_i(X,W)-f_i\!\left((X-\delta)A^{-1},Q_n(AW),b+\delta W\right)\right\|_F^2 .
$$

Without rounding, $(X-\delta)A^{-1}AW+b+\delta W=XW+b$ for invertible $A$. With weight rounding alone, the transformed output minus the original is $(X-\delta)A^{-1}[Q_n(AW)-AW]$.

**Released code**

[`quantize/affinequant.py` line 147](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L147) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    loss_func = torch.nn.MSELoss()
```

[`quantize/affinequant.py` lines 265–270](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L265-L270) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
                    with traincast():
                        qlayer.smooth_and_quant_temporary(lm.model.config.num_attention_heads, maskqkv, maskfc, use_matrix=use_matrix, use_ln_matrix=use_ln_matrix)
                        quant_out = qlayer(quant_inps[index:index+args.batch_size,], attention_mask=attention_mask_batch,position_ids=position_ids)[0]
                        loss = loss_func(fp_inps[index:index+args.batch_size,], quant_out)
                        if args.aug_loss:
                            loss += loss_func(fp_inps_2[index:index+args.batch_size,], quant_out)
```

The tensor compared with the reference is the first component of the decoder block’s return value. The loss takes the mean over every batch, token and hidden coordinate. The code constructs the transformed linears before running the block. There is no label loss or independent weight-error loss in this update.

**Comparison** · **Same target quantity, different inputs in later blocks.** For a fixed shape, a mean differs from a squared Frobenius sum by a constant. The release also fits clipping parameters, can pass activations through $Q_a$, and can add a second target. The two input streams below specify the difference from Eq. (4).

### 2. Resolve the two Llama-2-7B commands

**Main body**

§3.3, p. 7 restricts post-normalization transforms to diagonal matrices for joint weight and activation quantization. §4.1, p. 8 gives stability-factor guidance. §3.2, Fig. 3, p. 6 specifies last-block epoch counts for two example configurations. The main body does not give these two complete Llama-2 commands.

**Released code**

[`scripts/Llama-2/Llama-2-7b/w2a16.sh` lines 1–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/Llama-2/Llama-2-7b/w2a16.sh#L1-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
--model /path/to/Llama-2-7b-hf --eval_ppl --save_dir ./fake_quant_model/Llama-2-7b-w2a16 \
--epochs 40 --output_dir ./log/Llama-2-7b-w2a16 --act-scales ./act_scales/Llama-2-7b.pt --act-shifts ./act_shifts/Llama-2-7b.pt \
--wbits 2 --abits 16 --lwc --aug_loss --let --use_ln_matrix --sf 1e-2
```

[`scripts/Llama-2/Llama-2-7b/w4a4.sh` lines 1–5](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/Llama-2/Llama-2-7b/w4a4.sh#L1-L5) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
CUDA_VISIBLE_DEVICES=0 python main.py \
--model /path/to/Llama-2-7b-hf --eval_ppl --save_dir ./fake_quant_model/Llama-2-7b-w4a4 \
--epochs 20 --output_dir ./log/Llama-2-7b-w4a4 --act-scales ./act_scales/Llama-2-7b.pt --act-shifts ./act_shifts/Llama-2-7b.pt \
--wbits 4 --abits 4 --lwc --let --use_matrix --sf 0.1 --let_lr 1e-3 --alpha 0.75 \
--tasks hendrycksTest,piqa,arc_easy,arc_challenge,boolq,hellaswag,winogrande
```

[`main.py` lines 317–326](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L317-L326) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    parser.add_argument("--save_dir", default=None, type=str, help="direction for saving fake quantization model")
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument("--real_quant", default=False, action="store_true",)
    parser.add_argument("--calib_dataset",type=str,default="wikitext2",
        choices=["wikitext2", "ptb", "c4", "mix","pile"],
        help="Where to extract calibration data from.",
    )
    parser.add_argument("--nsamples", type=int, default=128, help="Number of calibration data samples.")
    parser.add_argument("--batch_size", type=int, default=1, help="batch size.")
    parser.add_argument("--seed", type=int, default=2, help="Seed for sampling the calibration data.")
```

[`main.py` lines 330–346](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L330-L346) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    parser.add_argument("--wbits", type=int, default=4)
    parser.add_argument("--abits", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--let_lr", type=float, default=5e-3)
    parser.add_argument("--lwc_lr", type=float, default=1e-2)
    parser.add_argument("--wd", type=float, default=0)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--let",default=False, action="store_true",help="activate learnable equivalent transformation")
    parser.add_argument("--lwc",default=False, action="store_true",help="activate learnable weight clipping")
    parser.add_argument("--aug_loss", default=False, action="store_true", help="calculate additional loss with same input")
    parser.add_argument("--symmetric",default=False, action="store_true", help="symmetric quantization")
    parser.add_argument("--use_matrix", default=False, action="store_true", help="qkt affine mateix or not")
    parser.add_argument("--use_ln_matrix",default=False, action="store_true", help="layernorm vector or matrix")
    parser.add_argument('--sf',"--stability_factor",type=float, default=1.0, help="stability factor for gradual mask")
    parser.add_argument("--a_dynamic_method", type=str, default="per_token", choices=["per_token"])
    parser.add_argument("--w_dynamic_method", type=str, default="per_channel", choices=["per_channel"])
```

Both commands use learned equivalent transformations (`let`) and learned weight clipping (`lwc`). Both request a saved model. Neither sets `--resume`, `--symmetric` or `--real_quant`. Let $\gamma$ denote `args.alpha`, the initialization exponent. The paper’s mask coefficient $\alpha$ is `args.sf`.

| Choice | W2A16 | W4A4 |
|---|---|---|
| Weight grid | 2 bits per output row | 4 bits per output row |
| Activation grid | Bypass | 4 bits per last-axis slice except probabilities |
| Norm → Q/K/V and norm → MLP inputs | Two separate $H\times H$ matrices | Two separate length-$H$ vectors |
| V → output | Head-block matrix | Head-block matrix |
| Q ↔ K | Reciprocal vector | Head-block matrix |
| Epochs per block | 40 | 20 |
| Extra target | Yes | No |
| $\gamma$, mask coefficient | 0.5, 0.01 | 0.75, 0.1 |
| Transform and shift rate, clipping rate | 0.005, 0.01 | 0.001, 0.01 |

The shell arguments override the parser. The task names on the final shell line do not enter calibration.

**Comparison** · **Partial match.** W4A4 follows the diagonal post-norm restriction. Its mask coefficient is 0.1 even though §4.1 describes 0.01 for larger models at three or more weight bits. The parser distinguishes the two scalars.

### 3. Select the other Llama recipes

**Main body**

§3.2, Eqs. (6)–(7) give the masked transform. §3.3 specifies diagonal post-norm scaling for joint quantization. §4.1 gives the stability-factor rule. The main body leaves these command-by-command switches unspecified.

**Released code**

[`scripts/Llama-2/Llama-2-13b/w2a16.sh` lines 2–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/Llama-2/Llama-2-13b/w2a16.sh#L2-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--model /PATH/TO/Llama-2-13b-hf --eval_ppl --save_dir ./fake_quant_model/Llama-2-13b-w2a16 \
--epochs 40 --output_dir ./log/Llama-2-13b-w2a16 \
--wbits 2 --abits 16 --lwc --aug_loss --let --tasks hendrycksTest,piqa,arc_easy,arc_challenge,boolq,hellaswag,winogrande
```

[`scripts/Llama-2/Llama-2-13b/w3a16.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/Llama-2/Llama-2-13b/w3a16.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/Llama-2-13b-w3a16/ \
--wbits 3 --abits 16 --lwc --let --tasks hendrycksTest,piqa,arc_easy,arc_challenge,boolq,hellaswag,winogrande
```

[`scripts/Llama-2/Llama-2-13b/w4a4.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/Llama-2/Llama-2-13b/w4a4.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/Llama-2-13b-w4a4 --act-scales ./act_scales/Llama-2-13b.pt --act-shifts ./act_shifts/Llama-2-13b.pt \
--wbits 4 --abits 4 --lwc --let --use_matrix --sf 0.1 --let_lr 1e-3 --alpha 0.75 \
```

[`scripts/Llama-2/Llama-2-7b/w2a16g64.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/Llama-2/Llama-2-7b/w2a16g64.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 40 --output_dir ./log/Llama-2-7b-w2a16g64 --act-scales ./act_scales/Llama-2-7b.pt --act-shifts ./act_shifts/Llama-2-7b.pt \
--wbits 2 --abits 16 --group_size 64 --lwc --aug_loss --let --use_ln_matrix --sf 1e-2
```

[`scripts/Llama-2/Llama-2-7b/w3a16.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/Llama-2/Llama-2-7b/w3a16.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/Llama-2-7b-w3a16 --act-scales ./act_scales/Llama-2-7b.pt --act-shifts ./act_shifts/Llama-2-7b.pt \
--wbits 3 --abits 16 --lwc --let --use_ln_matrix --sf 1e-2
```

[`scripts/Llama-2/Llama-2-7b/w3a16g128.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/Llama-2/Llama-2-7b/w3a16g128.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/Llama-2-7b-w3a16g128 \
--wbits 3 --abits 16 --group_size 128 --lwc --let --tasks hendrycksTest,piqa,arc_easy,arc_challenge,boolq,hellaswag,winogrande
```

[`scripts/Llama-2/Llama-2-7b/w4a16.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/Llama-2/Llama-2-7b/w4a16.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/Llama-2-7b-w4a16 \
--wbits 4 --abits 16 --lwc --let --tasks hendrycksTest,piqa,arc_easy,arc_challenge,boolq,hellaswag,winogrande
```

[`scripts/llama/llama-13b/w3a16g128.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/llama/llama-13b/w3a16g128.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/llama-13b-w3a16g128 --act-scales ./act_scales/llama-13b.pt --act-shifts ./act_shifts/llama-13b.pt \
--wbits 3 --abits 16 --group_size 128 --lwc --let --use_ln_matrix --sf 1e-2
```

[`scripts/llama/llama-13b/w4a4.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/llama/llama-13b/w4a4.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/llama-13b-w4a4 --act-scales ./act_scales/llama-13b.pt --act-shifts ./act_shifts/llama-13b.pt \
--wbits 4 --abits 4 --lwc --let --aug_loss --use_matrix --sf 0.1 \
```

[`scripts/llama/llama-30b/w4a4.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/llama/llama-30b/w4a4.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/llama-30b-w4a4 --act-scales ./act_scales/llama-30b.pt --act-shifts ./act_shifts/llama-30b.pt \
--wbits 4 --abits 4 --lwc --let --alpha 0.75 --aug_loss --use_matrix --sf 0.1 \
```

[`scripts/llama/llama-7b/w2a16.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/llama/llama-7b/w2a16.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 40 --output_dir ./log/llama-7b-w2a16 --act-scales ./act_scales/llama-7b.pt --act-shifts ./act_shifts/llama-7b.pt \
--wbits 2 --abits 16 --lwc --aug_loss --let --use_ln_matrix --sf 1e-2
```

[`scripts/llama/llama-7b/w4a4.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/llama/llama-7b/w4a4.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/llama-7b-w4a4 --act-scales ./act_scales/llama-7b.pt --act-shifts ./act_shifts/llama-7b.pt \
--wbits 4 --abits 4 --lwc --let --aug_loss --use_matrix --sf 0.1 \
```

The 40 Llama scripts cover Llama-1 at 7B, 13B and 30B and Llama-2 at 7B and 13B. Each directory has W2A16 with full rows, groups of 64 or groups of 128, W3A16 and W4A16 with full rows or groups of 128, and W4A4 with full rows. A suffix `g` followed by a size selects contiguous input groups within each output row. W2 uses 40 epochs, the rest 20. W2 adds the second target. W3 and W4 weight-only use one target. All A16 scripts use vector Q/K scaling and default $\gamma$ and learning rates. V/output always uses a matrix.

| Released scripts | Post-norm | Q/K | `sf` | $\gamma$ | Transform rate | Extra target |
|---|---|---|---:|---:|---:|---|
| Llama-1, all A16 | Matrix | Vector | 0.01 | 0.5 | 0.005 | W2 only |
| Llama-2-7B, W2 variants and ungrouped W3A16 | Matrix | Vector | 0.01 | 0.5 | 0.005 | W2 only |
| Llama-2-7B, W3A16g128 and both W4A16 | Vector | Vector | 1 | 0.5 | 0.005 | No |
| Llama-2-13B, all A16 | Vector | Vector | 1 | 0.5 | 0.005 | W2 only |
| Llama-1-7B and 13B, W4A4 | Vector | Matrix | 0.1 | 0.5 | 0.005 | Yes |
| Llama-1-30B, W4A4 | Vector | Matrix | 0.1 | 0.75 | 0.005 | Yes |
| Both Llama-2 sizes, W4A4 | Vector | Matrix | 0.1 | 0.75 | 0.001 | No |

A vector at a norm removes the explicit inverse multiplication there. A vector at Q/K leaves only paired channel scaling. Neither choice removes the V/output transform.

**Comparison** · **Recipe-dependent.** The diagonal W4A4 rule holds throughout. The A16 scripts can omit both matrix flags and inherit `sf=1`. Changing only group size on Llama-2-7B W3 also changes the basis family and the mask coefficient.

### 4. Select the OPT recipes

**Main body**

§4.1, p. 8 sets $\alpha=1$ for OPT through 6.7B, 0.01 for larger models at three or more bits, and describes a choice among $10^{-2},10^{-3},10^{-4}$ for the remaining cases.

**Released code**

[`scripts/opt/opt-125m/w2a16g128.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/opt/opt-125m/w2a16g128.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 40 --output_dir ./log/opt-125m-w2a16g128 --act-scales ./act_scales/opt-125m.pt --act-shifts ./act_shifts/opt-125m.pt \
--wbits 2 --abits 16 --group_size 128 --lwc --let --use_ln_matrix --sf 1.0
```

[`scripts/opt/opt-1.3b/w2a16g128.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/opt/opt-1.3b/w2a16g128.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 40 --output_dir ./log/opt-1.3b-w2a16g128 --act-scales ./act_scales/opt-1.3b.pt --act-shifts ./act_shifts/opt-1.3b.pt \
--wbits 2 --abits 16 --group_size 128 --lwc --let --use_ln_matrix --sf 0.1
```

[`scripts/opt/opt-1.3b/w3a16.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/opt/opt-1.3b/w3a16.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/opt-1.3b-w3a16 --act-scales ./act_scales/opt-1.3b.pt --act-shifts ./act_shifts/opt-1.3b.pt \
--wbits 3 --abits 16 --lwc --let --use_ln_matrix --sf 0.1
```

[`scripts/opt/opt-2.7b/w2a16g128.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/opt/opt-2.7b/w2a16g128.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 40 --output_dir ./log/opt-2.7b-w2a16g128 --act-scales ./act_scales/opt-2.7b.pt --act-shifts ./act_shifts/opt-2.7b.pt \
--wbits 2 --abits 16 --group_size 128 --lwc --let --use_ln_matrix --sf 0.1
```

[`scripts/opt/opt-2.7b/w2a16g64.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/opt/opt-2.7b/w2a16g64.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 40 --output_dir ./log/opt-2.7b-w2a16g64 --act-scales ./act_scales/opt-2.7b.pt --act-shifts ./act_shifts/opt-2.7b.pt \
--wbits 2 --abits 16 --group_size 64 --lwc --let --use_ln_matrix --sf 1.0
```

[`scripts/opt/opt-2.7b/w3a16.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/opt/opt-2.7b/w3a16.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/opt-2.7b-w3a16 --act-scales ./act_scales/opt-2.7b.pt --act-shifts ./act_shifts/opt-2.7b.pt \
--wbits 3 --abits 16 --lwc --let --use_ln_matrix --sf 0.1
```

[`scripts/opt/opt-6.7b/w3a16.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/opt/opt-6.7b/w3a16.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/opt-6.7b-w3a16 --act-scales ./act_scales/opt-6.7b.pt --act-shifts ./act_shifts/opt-6.7b.pt \
--wbits 3 --abits 16 --lwc --let --use_ln_matrix --sf 0.1
```

[`scripts/opt/opt-6.7b/w3a16g128.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/opt/opt-6.7b/w3a16g128.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/opt-6.7b-w3a16g128 --act-scales ./act_scales/opt-6.7b.pt --act-shifts ./act_shifts/opt-6.7b.pt \
--wbits 3 --abits 16 --group_size 128 --lwc --let --use_ln_matrix --sf 1.0
```

[`scripts/opt/opt-13b/w2a16g128.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/opt/opt-13b/w2a16g128.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 40 --output_dir ./log/opt-13b-w2a16g128 --act-scales ./act_scales/opt-13b.pt --act-shifts ./act_shifts/opt-13b.pt \
--wbits 2 --abits 16 --group_size 128 --lwc --let --use_ln_matrix --sf 1e-2
```

[`scripts/opt/opt-30b/w4a16.sh` lines 3–4](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/scripts/opt/opt-30b/w4a16.sh#L3-L4) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```bash
--epochs 20 --output_dir ./log/opt-30b-w4a16 --act-scales ./act_scales/opt-30b.pt --act-shifts ./act_shifts/opt-30b.pt \
--wbits 4 --abits 16 --lwc --let --use_ln_matrix --sf 1e-2
```

All 36 OPT scripts use activation bypass, norm matrices, a V/output matrix, vector Q/K, both learned parameter families, a single target, default rates and $\gamma=0.5$. W2 runs for 40 epochs and W3/W4 for 20. The entries below are the mask coefficient actually passed.

| OPT | W2g128 | W2g64 | W3 | W3g128 | W4 | W4g128 |
|---|---:|---:|---:|---:|---:|---:|
| 125M | 1 | 1 | 1 | 1 | 1 | 1 |
| 1.3B | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 | 0.1 |
| 2.7B | 0.1 | 1 | 0.1 | 1 | 1 | 1 |
| 6.7B | 1 | 1 | 0.1 | 1 | 1 | 1 |
| 13B and 30B | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 | 0.01 |

**Comparison** · **Differs for several smaller models.** At a fixed raw matrix, `sf=0.1` multiplies every admitted off-diagonal value and its incoming gradient by one tenth compared with `sf=1`.

### 5. Draw the calibration windows

**Main body**

§3.1, Eq. (4) takes block activations $X$. The main body does not specify the calibration corpus, tokenizer, window count, length, seed or sampling law.

**Released code**

[`main.py` lines 362–367](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L362-L367) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
    args.dtype = torch.float32
```

[`main.py` lines 387–396](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L387-L396) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    # load model
    if args.net is None:
        args.net = args.model.split('/')[-1]
    # assert args.net in net_choices
    args.model_family = args.net.split('-')[0]
    lm = LMClass(args)
    lm.seqlen = 2048
    lm.model.eval()
    for param in lm.model.parameters():
        param.requires_grad = False
```

[`datautils.py` lines 174–178](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/datautils.py#L174-L178) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
def get_loaders(
    name, nsamples=128, seed=0, seqlen=2048, model='',
):
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, model)
```

[`datautils.py` lines 35–42](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/datautils.py#L35-L42) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
def get_wikitext2(nsamples, seed, seqlen, model):
    print("get_wikitext2")
    traindata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='train')
    testdata = load_dataset('wikitext', 'wikitext-2-raw-v1', split='test')

    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)
    trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')
```

[`datautils.py` lines 45–54](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/datautils.py#L45-L54) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc
```

Use the slow tokenizer associated with the model. Join all WikiText-2 raw training texts in order with two newlines, tokenize once with the tokenizer’s own special-token defaults, then sample 128 length-2048 windows in draw order. For $L$ tokens the inclusive start range is $[0,L-2049]$, so even the last possible draw leaves one trailing token. The entry point seeds Python, NumPy, PyTorch and CUDA with 2. The loader reseeds Python to 2 before drawing starts. Draws may overlap or repeat. The test encoding and cloned targets are unused by the fitting loop.

**Comparison** · **Code choice.** Calibration uses only the input IDs. Splitting before tokenization, sampling distinct windows or including the last mathematically valid start would change $X$.

### 6. Measure input extrema and running midpoints on the original model

**Main body**

§3.1 after Eq. (2) relates diagonal transformations to weight and activation statistics. §3.2 calls for diagonal initialization. The main body gives no rule for collecting these statistics or initializing $\delta$.

**Released code**

[`generate_act_scale_shift.py` lines 99–103](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/generate_act_scale_shift.py#L99-L103) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
def build_model_and_tokenizer(model_name):
    kwargs = {"torch_dtype": torch.float16, "device_map": "auto"}
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, **kwargs)
    return model, tokenizer
```

[`generate_act_scale_shift.py` lines 109–118](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/generate_act_scale_shift.py#L109-L118) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    parser.add_argument('--scales-output-path', type=str, default='./act_scales/',
                        help='where to save the act scales')
    parser.add_argument('--shifts-output-path', type=str, default='./act_shifts/',
                        help='where to save the act shifts')
    parser.add_argument("--calib_dataset",type=str,default="wikitext2",
        choices=["wikitext2", "ptb", "c4", "mix","pile"],
        help="Where to extract calibration data from.",)
    parser.add_argument('--num-samples', type=int, default=128)
    parser.add_argument('--seq-len', type=int, default=2048)
    parser.add_argument("--seed", type=int, default=2, help="Seed for sampling the calibration data.")
```

[`generate_act_scale_shift.py` lines 123–144](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/generate_act_scale_shift.py#L123-L144) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
@torch.no_grad()
def main():
    args = parse_args()
    model, tokenizer = build_model_and_tokenizer(args.model)
    dataloader, _ = get_loaders(
    args.calib_dataset,
    nsamples=args.num_samples,
    seed=args.seed,
    model=args.model,
    seqlen=args.seq_len,
    )
    
    args.net = args.model.split('/')[-1]
    act_scales = get_act_scales(model, dataloader,args.num_samples)
    save_path = os.path.join(args.scales_output_path,f'{args.net}.pt')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(act_scales, save_path)

    act_shifts = get_act_shifts(model, dataloader,args.num_samples)
    save_path = os.path.join(args.shifts_output_path,f'{args.net}.pt')
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(act_shifts, save_path)
```

[`generate_act_scale_shift.py` lines 25–52](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/generate_act_scale_shift.py#L25-L52) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
def get_act_scales(model, dataloader, num_samples=128):
    model.eval()
    device = next(model.parameters()).device
    act_scales = {}

    def stat_tensor(name, tensor):
        hidden_dim = tensor.shape[-1]
        tensor = tensor.view(-1, hidden_dim).abs().detach()
        comming_max = torch.max(tensor, dim=0)[0].float().cpu()
        if name in act_scales:
            act_scales[name] = torch.max(act_scales[name], comming_max)
        else:
            act_scales[name] = comming_max

    def stat_input_hook(m, x, y, name):
        if isinstance(x, tuple):
            x = x[0]
        stat_tensor(name, x)

    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            hooks.append(
                m.register_forward_hook(
                    functools.partial(stat_input_hook, name=name)))

    for i in tqdm(range(num_samples)):
        model(dataloader[i][0].to(device))
```

[`generate_act_scale_shift.py` lines 59–88](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/generate_act_scale_shift.py#L59-L88) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
def get_act_shifts(model, dataloader, num_samples=128):
    model.eval()
    device = next(model.parameters()).device
    act_shifts = {}

    def stat_tensor(name, tensor):
        hidden_dim = tensor.shape[-1]
        tensor = tensor.view(-1, hidden_dim).detach()
        comming_max = torch.max(tensor, dim=0)[0].float().cpu()
        comming_min = torch.min(tensor, dim=0)[0].float().cpu()
        if name in act_shifts:
            act_shifts[name] = 0.99*act_shifts[name] + 0.01 *((comming_max+comming_min)/2)
        else:
            act_shifts[name] = (comming_max+comming_min)/2

    def stat_input_hook(m, x, y, name):
        if isinstance(x, tuple):
            x = x[0]
        stat_tensor(name, x)

    hooks = []
    for name, m in model.named_modules():
        if isinstance(m, nn.Linear):
            hooks.append(
                m.register_forward_hook(
                    functools.partial(stat_input_hook, name=name))
            )

    for i in tqdm(range(num_samples)):
        model(dataloader[i][0].to(device))
```

This is a separate preparation pass. The loader above constructs the windows, irrespective of the tokenizer object returned by the model builder. Run the original FP16 model in evaluation mode with gradients off. Hook the input of every `nn.Linear` by its full module name. Flatten all leading axes, keeping the last feature axis. First accumulate the maximum absolute input per channel across all tokens and windows. In a second pass over the same windows, take the signed maximum and minimum of each channel within the current window. Initialize its shift to their midpoint and update with $0.99$ times the preceding shift plus $0.01$ times the current midpoint. Extrema are moved to float32 on CPU before accumulation. Save separate name-to-vector dictionaries.

**Comparison** · **Code choice.** The maximum is order-independent for finite data. The running midpoint depends on order. OPT uses both statistics. Llama later discards the shift values.

### 7. Load the frozen model, statistics and cached token windows

**Main body**

§3.1, Eq. (4) treats the original weights as fixed. §3.3 describes precision during optimization and inference. The main body does not specify a file layout, loader cache or starting checkpoint conversion.

**Released code**

[`pyproject.toml` lines 15–16](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/pyproject.toml#L15-L16) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```toml
dependencies = [
    "datasets==2.14.7","einops","jsonlines","numexpr",
```

[`pyproject.toml` lines 22–24](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/pyproject.toml#L22-L24) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```toml
    "accelerate", "sentencepiece", "tokenizers>=0.12.1",
    "torch>=2.0.0", "torchvision", 
    "transformers==4.35.2", 
```

[`quantize/affinequant.py` line 7](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L7) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
import auto_gptq.nn_modules.qlinear.qlinear_cuda as qlinear_cuda
```

[`models/LMClass.py` lines 18–28](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/LMClass.py#L18-L28) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = args.model
        self.batch_size_per_gpu = args.batch_size

        self.model_config = args.model
        config = AutoConfig.from_pretrained(args.model)
        self.tokenizer = AutoTokenizer.from_pretrained(args.model, use_fast=False,legacy=False)
        # self.model = AutoModelForCausalLM.from_pretrained(args.model, config=config, device_map='cpu',torch_dtype=config.torch_dtype)
        self.model = AutoModelForCausalLM.from_pretrained(args.model, config=config, device_map='cpu',torch_dtype=torch.float16)
        self.seqlen = self.model.config.max_position_embeddings
        self.model.eval()
```

[`main.py` line 315](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L315) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    parser.add_argument("--cache_dir", default="./cache", type=str, help="cache dir of dataset, leading to faster debug")
```

[`main.py` lines 442–478](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L442-L478) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    # act scales and shifts
    if args.act_scales is None:
        args.act_scales = f'./act_scales/{args.net}.pt'
    if args.act_shifts is None:
        args.act_shifts = f'./act_shifts/{args.net}.pt'

    # quantization
    if args.wbits < 16 or args.abits <16:
        logger.info("=== start quantization ===")
        tick = time.time()     
        # load calibration dataset
        cache_dataloader = f'{args.cache_dir}/dataloader_{args.model_family}_{args.calib_dataset}_{args.nsamples}.cache'
        if os.path.exists(cache_dataloader):
            dataloader = torch.load(cache_dataloader)
            logger.info(f"load calibration from {cache_dataloader}")
        else:
            dataloader, _ = get_loaders(
                args.calib_dataset,
                nsamples=args.nsamples,
                seed=args.seed,
                model=args.model,
                seqlen=lm.seqlen,
            )
            torch.save(dataloader, cache_dataloader)    
        act_scales = None
        act_shifts = None
        if args.let:
            act_scales = torch.load(args.act_scales)
            act_shifts = torch.load(args.act_shifts)
        affinequant(
            lm,
            args,
            dataloader,
            act_scales,
            act_shifts,
            logger,
        )
```

The initial checkpoint is loaded in FP16 on CPU. The outer driver sets evaluation mode, overrides the wrapper’s sequence length to 2048 for calibration and freezes the pretrained parameters as shown above. `args.net` defaults to the model path’s last component and `model_family` to the part preceding its first hyphen. Cache hits supply the entire saved list. The key omits seed, exact tokenizer, full model name and length. On a miss the list is sampled and cached. Both statistics files are loaded whenever `--let` is present, even on Llama and on resume.

**Input gap.** No activation dictionaries or pretrained base weights are in the pinned tree. For the two running scripts the placeholder basename `Llama-2-7b-hf` would generate `Llama-2-7b-hf.pt`, while the commands explicitly request `Llama-2-7b.pt` in each directory. Reproduction requires both paths to point to the corresponding generated dictionaries. Scripts without overrides use the basename including `-hf`. AutoGPTQ is imported even for the fake-quantized route. The project pins datasets 2.14.7 and Transformers 4.35.2, with PyTorch 2.0.0 or later. The release leaves the particular CUDA and PyTorch builds open.

**Comparison** · **Agreement on freezing.** The initial FP16 conversion, cache reuse and external files determine the actual inputs. The repository alone does not fix the original checkpoint revision, cached windows or supplied statistics.

## Block targets and parameters

### 8. Capture the first decoder input and shared attention metadata

**Main body**

§3.1, Eq. (4) starts at the input of a transformer block. The main body does not specify how the first such tensor or the attention metadata are obtained.

**Released code**

[`quantize/affinequant.py` lines 33–64](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L33-L64) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    model = lm.model
    dev = lm.device
    use_cache = model.config.use_cache
    model.config.use_cache = False
    is_llama = False
    if "llama" in args.net.lower():
        is_llama = True
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        DecoderLayer = QuantLlamaDecoderLayer
        pairs = {
            "q_proj":"qkv",
            "o_proj":"out",
            "up_proj":"fc1"
        }
        layer_name_prefix = "model.layers"
    elif "opt" in args.net.lower():
        layers = model.model.decoder.layers
        model.model.decoder.embed_tokens = model.model.decoder.embed_tokens.to(dev)
        model.model.decoder.embed_positions = model.model.decoder.embed_positions.to(dev)
        if hasattr(model.model.decoder, "project_out") and model.model.decoder.project_out:
            model.model.decoder.project_out = model.model.decoder.project_out.to(dev)
        if hasattr(model.model.decoder, "project_in") and model.model.decoder.project_in:
            model.model.decoder.project_in = model.model.decoder.project_in.to(dev)
        DecoderLayer = QuantOPTDecoderLayer
        pairs = {
            "q_proj":"qkv",
            "out_proj":"out",
            "fc1":"fc1"
        }
        layer_name_prefix = "model.decoder.layers"
```

[`quantize/affinequant.py` lines 76–90](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L76-L90) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    layers[0] = layers[0].to(dev)
    if args.deactive_amp and args.epochs>0:
        dtype = torch.float
        traincast = nullcontext
    else:
        dtype = args.dtype
        traincast = torch.cuda.amp.autocast
    inps = torch.zeros(
        (args.nsamples, lm.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {"i": 0}

    model_dtype = model.dtype
    with torch.no_grad():
        model.to(args.dtype)
```

[`quantize/affinequant.py` lines 98–121](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L98-L121) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            if self.is_llama:
                cache["position_ids"] = kwargs["position_ids"]
            raise ValueError

    layers[0] = Catcher(layers[0])
    layers[0].is_llama = is_llama

    with torch.no_grad():
        for batch in dataloader:
            if cache["i"] >= args.nsamples:
                break
            try:
                model(batch[0].to(dev))
            except ValueError:
                pass
    
    with torch.no_grad():
        model.to(model_dtype)
    # move embedding layer and first layer to cpu
    layers[0] = layers[0].module
```

[`quantize/affinequant.py` lines 140–151](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L140-L151) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    # same input of first layer for fp model and quant model
    quant_inps = inps
    fp_inps = copy.deepcopy(inps)   # take output of fp model as input
    fp_inps_2 = copy.deepcopy(inps) if args.aug_loss else None # take output of quantization model as input
    
    attention_mask = cache["attention_mask"]
    attention_mask_batch = attention_mask.repeat(args.batch_size,1,1,1) if args.deactive_amp else attention_mask.repeat(args.batch_size,1,1,1).float()
    loss_func = torch.nn.MSELoss()
    if is_llama:
        position_ids = cache["position_ids"]
    else:
        position_ids = None
```

Temporarily disable the model cache. Bring the embedding path and first layer to the device. Cast the model to the requested float32, insert the catcher at layer zero and call the model once per input, using only the IDs. Each call copies the incoming hidden state into a zero-initialized $[128,2048,H]$ array. The intentional exception stops the rest of the forward. The catch also swallows other `ValueError` exceptions. Restore the model dtype and first layer.

The most recently captured additive attention mask and, for Llama, position IDs serve all samples. The training mask is repeated on the batch dimension and converted to float32 when AMP is active. The code expects a tensor mask supporting `repeat`. Set $Z_0$ to the captured array and $X_0$ to a deep copy. With the additional loss, reserve another copy for the second target.

**Comparison** · **Code choice.** The two streams start equal and have independent storage. Reusing one mask and position sequence presumes compatible fixed-length inputs.

### 9. Configure the quantizers and wrap only decoder linears

**Main body**

§3.1, Eq. (1) defines a scalar pseudo-quantizer. Eq. (4) explicitly quantizes transformed weights. §3.3 distinguishes weight-only from weight-and-activation quantization. The main body does not enumerate the quantizer objects, axes or probability bit width.

**Released code**

[`main.py` lines 400–435](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L400-L435) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    args.weight_quant_params = {
        "n_bits": args.wbits,
        "per_channel_axes": [0],
        "symmetric": args.symmetric,
        "dynamic_method": args.w_dynamic_method,
        "group_size": args.group_size,
        "lwc":args.lwc
    }
    args.act_quant_params = {
        "n_bits":  args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": args.a_dynamic_method,
    }
    args.q_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": args.a_dynamic_method,
    }
    args.k_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": args.a_dynamic_method,
    }
    args.v_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": args.a_dynamic_method,
    }
    args.p_quant_params = {
        "n_bits": 16,
        "metric": "fix0to1",
    }
```

[`quantize/int_linear.py` lines 16–44](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/int_linear.py#L16-L44) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def __init__(
        self,
        org_module: nn.Linear,
        weight_quant_params: dict = {},
        act_quant_params: dict = {},
        disable_input_quant=False,
    ):
        super().__init__()
        self.fwd_kwargs = dict()
        self.fwd_func = F.linear
        self.register_buffer('weight',org_module.weight)
        if org_module.bias is not None:
            self.register_buffer('bias',org_module.bias)
        else:
            self.bias = None
        self.in_features = org_module.in_features
        self.out_features = org_module.out_features
        # de-activate the quantized forward default
        self.use_weight_quant = False
        self.use_act_quant = False
        # initialize quantizer
        self.weight_quantizer = UniformAffineQuantizer(**weight_quant_params,shape=org_module.weight.shape)
        if not disable_input_quant:
            self.act_quantizer = UniformAffineQuantizer(**act_quant_params)
        else:
            self.act_quantizer = None

        self.disable_input_quant = disable_input_quant
        self.use_temporary_parameter = False
```

[`models/int_llama_layer.py` lines 72–95](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L72-L95) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.k_proj = QuantLinear(
            org_module.k_proj,
            args.weight_quant_params,
            args.act_quant_params,
        )
        self.v_proj = QuantLinear(
            org_module.v_proj,
            args.weight_quant_params,
            args.act_quant_params,
        )
        self.q_proj = QuantLinear(
            org_module.q_proj,
            args.weight_quant_params,
            args.act_quant_params,
        )
        self.o_proj = QuantLinear(
            org_module.o_proj, args.weight_quant_params, args.act_quant_params
        )
        self.qkt_matmul = QuantMatMul(
            args.q_quant_params, args.k_quant_params, matmul_func=torch.matmul
        )
        self.pv_matmul = QuantMatMul(
            args.p_quant_params, args.v_quant_params, matmul_func=torch.matmul
        )
```

[`models/int_llama_layer.py` lines 33–42](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L33-L42) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.gate_proj = QuantLinear(org_module.gate_proj,
                                           args.weight_quant_params,
                                           args.act_quant_params)
        self.down_proj = QuantLinear(org_module.down_proj,
                                           args.weight_quant_params,
                                           args.act_quant_params)
        self.up_proj = QuantLinear(org_module.up_proj,
                                           args.weight_quant_params,
                                           args.act_quant_params)
        self.act_fn = ACT2FN[hidden_act]
```

[`models/int_opt_layer.py` lines 46–69](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L46-L69) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.k_proj = QuantLinear(
            org_module.k_proj,
            args.weight_quant_params,
            args.act_quant_params,
        )
        self.v_proj = QuantLinear(
            org_module.v_proj,
            args.weight_quant_params,
            args.act_quant_params,
        )
        self.q_proj = QuantLinear(
            org_module.q_proj,
            args.weight_quant_params,
            args.act_quant_params,
        )
        self.out_proj = QuantLinear(
            org_module.out_proj, args.weight_quant_params, args.act_quant_params
        )
        self.qkt_matmul = QuantMatMul(
            args.q_quant_params, args.k_quant_params, matmul_func=torch.bmm
        )
        self.pv_matmul = QuantMatMul(
            args.p_quant_params, args.v_quant_params, matmul_func=torch.bmm
        )
```

[`models/int_opt_layer.py` lines 250–265](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L250-L265) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.self_attn_layer_norm = AffineLayerNorm(
            ori_layer.self_attn_layer_norm
        )
        self.fc1 = QuantLinear(
            ori_layer.fc1,
            weight_quant_params=args.weight_quant_params,
            act_quant_params=args.act_quant_params,
        )
        self.fc2 = QuantLinear(
            ori_layer.fc2,
            weight_quant_params=args.weight_quant_params,
            act_quant_params=args.act_quant_params,
        )
        self.final_layer_norm = AffineLayerNorm(
            ori_layer.final_layer_norm
        )
```

Replace each decoder block as it is reached. Llama has seven quantized linears, namely Q, K, V, output, gate, up and down. OPT has six, namely Q, K, V, output, fc1 and fc2. Each linear starts from the original stored weight and optional bias as buffers. Each has a weight quantizer with the stored shape and an independent input quantizer. There are separate quantizers for the two operands of each attention product. Probability has 16 bits and a special metric. Q, K, V and all linear inputs use `abits`. Embeddings, the decoder’s terminal normalization, any external projections and the language model head stay outside this replacement loop.

**Comparison** · **Partial match.** The weight operation implements the paper’s $Q_n$. The release also defines exactly which inputs are rounded in W4A4, including activations inside attention.

### 10. Allocate one pair of learned clipping logits per weight slice

**Main body**

§3.1, Eq. (1) uses $\Delta$ and a zero point. Eq. (4) names $A$ and $\delta$ as optimization variables. The main body gives no learned clipping parameterization or group-padding rule.

**Released code**

[`quantize/quantizer.py` lines 41–47](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/quantizer.py#L41-L47) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.symmetric = symmetric
        assert 2 <= n_bits <= 16, "bitwidth not supported"
        self.n_bits = n_bits
        self.qmin = 0
        self.qmax = 2 ** (n_bits) - 1
        self.per_channel_axes = per_channel_axes
        self.metric = metric
```

[`quantize/quantizer.py` lines 59–77](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/quantizer.py#L59-L77) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.deficiency = 0
        self.lwc = lwc
        
        init_value = 4.             # inti value of learnable weight clipping
        if lwc:
            if group_size:
                dim1 = int(shape[0]*math.ceil(shape[1]/group_size))
                self.deficiency = shape[-1]%group_size
                if self.deficiency > 0:
                    self.deficiency = group_size - self.deficiency
                    assert self.symmetric   # support for mlc-llm symmetric quantization
            else:
                dim1 = shape[0]
            self.upbound_factor = nn.Parameter(torch.ones((dim1,1)).cuda()*init_value)
            self.lowbound_factor = nn.Parameter(torch.ones((dim1,1)).cuda()*init_value)
        self.sigmoid = nn.Sigmoid()

        self.enable = True
        self.group_size = group_size
```

These parameters are allocated by the weight-quantizer constructor when the block is wrapped, before the first reference call. For an $m\times d$ stored weight use $m$ pairs for full rows or $m\lceil d/g\rceil$ pairs for size-$g$ groups. Each logit starts at 4, so both initial multipliers are $\sigma(4)$, strictly below 1. A partial group computes a padding length and asserts symmetry. The asymmetric scripts therefore require exact divisibility when grouping. Activations get no learned clipping factors.

**Comparison** · **Code addition.** The grid endpoints become differentiable functions of separately learned upper and lower logits in addition to the transformations.

### 11. Compute the reference outputs before changing the current block

**Main body**

§3.1, Eq. (4) compares a reference $f_i(X,W)$ and a transformed block constructed from the same $X$. The main body does not define separate prefixes or a second reference.

**Released code**

[`quantize/affinequant.py` lines 158–178](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L158-L178) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    for i in range(len(layers)):
        logger.info(f"=== Start quantize layer {i} ===")
        layer = layers[i].to(dev)
        qlayer = DecoderLayer(lm.model.config, layer, args)

        with torch.no_grad():
            qlayer.to(args.dtype)
        # obtain output of full-precision model
        qlayer.set_quant_state(weight_quant=False, act_quant=False)
        if args.epochs > 0:
            with torch.no_grad():
                with torch.cuda.amp.autocast():
                    for j in range(args.nsamples):
                        fp_inps[j] = qlayer(fp_inps[j].unsqueeze(0), attention_mask=attention_mask,position_ids=position_ids)[0]
                        if args.aug_loss:
                            fp_inps_2[j] = qlayer(quant_inps[j].unsqueeze(0), attention_mask=attention_mask,position_ids=position_ids)[0]

        # init smooth parameters
        qlayer.set_quant_state(weight_quant=False, act_quant=True)  # weight will be manually quantized before forward
        qlayer.let = args.let
        use_shift = True 
```

[`models/int_llama_layer.py` lines 272–280](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L272-L280) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        # setting weight quantization here does not affect actual forward pass
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
        names = []
        for name, m in self.named_modules():
            if isinstance(m, (QuantLinear, QuantMatMul)):
                names.append(name)
                m.set_quant_state(weight_quant, act_quant)
```

[`models/int_opt_layer.py` lines 348–356](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L348-L356) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        # setting weight quantization here does not affect actual forward pass
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
        names = []
        for name, m in self.named_modules():
            if isinstance(m, (QuantLinear, QuantMatMul)):
                names.append(name)
                m.set_quant_state(weight_quant, act_quant)
```

Let $B_i$ be the newly wrapped, unmodified block with both quantization switches off. For positive epoch counts evaluate the block under no-grad and CUDA autocast on each single sample. Overwrite the floating stream with $X_{i+1}=B_i(X_i)$. If enabled, write $B_i(Z_i)$ into the auxiliary buffer from scratch. Leave $Z_i$ intact. Each reference is the block’s output after both residual paths, as specified below. The reference uses the wrapper’s forward, so “floating” here denotes disabled quantizers and does not guarantee every operation runs in float32.

Then enable activation quantization and keep automatic weight quantization off. Temporary weights will be rounded explicitly. At A16 the activation objects return their inputs unchanged.

**Comparison** · **Different after the first block.** The ordinary target follows the floating prefix, while the fitted block receives the completed quantized prefix. The extra target isolates the current block’s change on that second input.

### 12. Initialize shared channel transforms and translations

**Main body**

§3.1, Eq. (4) introduces shifts. The discussion after Eq. (2) mentions statistics for diagonal entries. §3.2, Eq. (5) and its following paragraph motivate a nonzero diagonal start. The main body does not give the exponent, floors, projections used as proxies or initial shifts.

**Released code**

[`quantize/affinequant.py` line 178](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L178) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        use_shift = True 
```

[`quantize/affinequant.py` lines 183–207](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L183-L207) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        use_matrix = args.use_matrix
        use_ln_matrix = args.use_ln_matrix
        if args.let:
            # init channel-wise scaling and shift
            if use_matrix:
                qlayer.register_parameter("qkt_smooth_scale",torch.nn.Parameter(torch.eye(layer.self_attn.q_proj.out_features,device=dev, dtype=dtype)))
            else:
                qlayer.register_parameter("qkt_smooth_scale",torch.nn.Parameter(torch.ones(layer.self_attn.q_proj.out_features,device=dev, dtype=dtype)))
            for name,module in qlayer.named_modules():
                if isinstance(module, QuantLinear):
                    for key in pairs.keys():
                        if key in name:
                            act = act_scales[f"{layer_name_prefix}.{i}.{name}"].to(device=dev, dtype=torch.float16).clamp(min=1e-5)
                            weight = module.weight.max(dim=0)[0].clamp(min=1e-5)
                            scale = (act.pow(args.alpha)/weight.pow(1-args.alpha)).clamp(min=1e-5)
                            if use_shift and not is_llama:
                                shift = act_shifts[f"{layer_name_prefix}.{i}.{name}"].to(device=dev, dtype=torch.float16)
                            else:
                                shift = torch.zeros_like(scale)
                            if (pairs[key] == "qkv" or pairs[key] == "fc1") and not use_ln_matrix:
                                qlayer.register_parameter(f"{pairs[key]}_smooth_shift",torch.nn.Parameter(shift.to(args.dtype)))
                                qlayer.register_parameter(f"{pairs[key]}_smooth_scale",torch.nn.Parameter(scale.to(args.dtype)))
                            else:
                                qlayer.register_parameter(f"{pairs[key]}_smooth_shift",torch.nn.Parameter(shift.to(args.dtype)))
                                qlayer.register_parameter(f"{pairs[key]}_smooth_scale",torch.nn.Parameter(torch.diag(scale.to(args.dtype))))
```

Use the module-name mapping captured in the driver. One Q input statistic and **Q’s weight alone** determine the shared Q/K/V transform. Use the output projection for the V/output transform. Llama uses up alone for the shared up/gate transform and OPT uses fc1. Read the corresponding original linear-input statistic from the full path for this block. For feature $j$, take $a_j$ as its FP16-cast activation maximum floored at $10^{-5}$ and $w_j=\max(10^{-5},\max_r U_{rj})$ from the float32 stored weight. The maximum is signed. Initialize

$$
s_j=\max\!\left(10^{-5},\,a_j^\gamma / w_j^{1-\gamma}\right).
$$

Preserve the half-precision activation operand through its power. A column with all negative entries uses the weight floor. Llama creates zero shifts, OPT reads the midpoint vector through FP16. Both become float32 learnable shifts. For Q/K/V and MLP inputs store $s$ as a vector unless `use_ln_matrix` is true. Otherwise form a diagonal matrix. The V/output scale is always a diagonal matrix at initialization. Independently initialize the Q/K transform to an identity matrix with `use_matrix` and a vector of ones otherwise. It has no shift.

**Comparison** · **Matches the diagonal start.** The release selects the actual values, sharing pattern, and initial shift by architecture. The statistic floor and the later raw-parameter threshold are separate operations.

### 13. Restore a fitted block or start a fresh optimizer

**Main body**

§3.2, Eqs. (8)–(9) refer to a learning rate for $A$. The main body does not specify the optimizer class, parameter groups, restart behavior or exact rates.

**Released code**

[`quantize/affinequant.py` lines 153–156](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L153-L156) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    if args.resume:
        affine_parameters = torch.load(args.resume)
    else:
        affine_parameters = {}
```

[`quantize/affinequant.py` lines 209–219](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L209-L219) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        if args.resume and i < len(affine_parameters):
            qlayer.load_state_dict(affine_parameters[i], strict=False)
        
        if args.epochs > 0 and not (args.resume and i < len(affine_parameters)):
            with torch.no_grad():
                qlayer.to(args.dtype)      # required for AMP training
            
            # create optimizer
            optimizer = torch.optim.AdamW(
                [{"params":qlayer.let_parameters(use_shift),"lr":args.let_lr}, {"params":qlayer.lwc_parameters(),"lr":args.lwc_lr}],weight_decay=args.wd)
            loss_scaler = utils.NativeScalerWithGradNormCount()
```

[`models/int_llama_layer.py` lines 337–358](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L337-L358) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def let_parameters(self, use_shift=True):
        params = []
        template = "smooth" if use_shift else "smooth_scale"
        for n, m in self.named_parameters():
            if n.find(template) > -1:
                params.append(m)
        return iter(params)  

    def lwc_parameters(self):
        params = []
        for n, m in self.named_parameters():
            if n.find('bound_factor') > -1:
                params.append(m)
        return iter(params)  

    def affine_parameters(self, use_shift=True):
        params = []
        template = "smooth" if use_shift else "smooth_scale"
        for n, m in self.named_parameters():
            if n.find('bound_factor') > -1 or n.find(template) > -1:
                params.append(m)
        return iter(params)  
```

[`models/int_opt_layer.py` lines 419–440](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L419-L440) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def let_parameters(self, use_shift=True):
        params = []
        template = "smooth" if use_shift else "smooth_scale"
        for n, m in self.named_parameters():
            if n.find(template) > -1:
                params.append(m)
        return iter(params)  

    def lwc_parameters(self):
        params = []
        for n, m in self.named_parameters():
            if n.find('bound_factor') > -1:
                params.append(m)
        return iter(params)  

    def affine_parameters(self, use_shift=True):
        params = []
        template = "smooth" if use_shift else "smooth_scale"
        for n, m in self.named_parameters():
            if n.find('bound_factor') > -1 or n.find(template) > -1:
                params.append(m)
        return iter(params)  
```

The scripts start with an empty dictionary. With `--resume`, load the dictionary once. After initializing block $i$, if $i$ is smaller than its length, load entry $i$ non-strictly and skip fitting this block. The test assumes contiguous integer keys. The file restores learned parameters, without optimizer moments. A restored block proceeds to the full-width mask and fold described below.

For each fresh block create AdamW and a new gradient scaler. With `use_shift=True`, all parameter names containing `smooth` get the transform rate, including shifts and Q/K. All `bound_factor` parameters get the clipping rate. Weight decay is explicitly zero. The scripts supply no scheduler, warmup or optimizer-level gradient clipping.

**Comparison** · **Code choice.** Each block begins with independent optimizer state. Changing the relative rates changes both the transformed operands and the grids fitted to them.

## Masked transforms

### 14. Build the hidden-width band for each epoch

**Main body**

§3.2, Eq. (5) gives $|a_{ii}|>\sum_{j\ne i}|a_{ij}|$ as a sufficient condition for invertibility. For matrix width $d$, Eq. (6) on p. 5 and the definition of $e$ on p. 6 give

$$
GM_{ij}=\begin{cases}
1 & i=j,\\
\alpha & 0<|i-j|\le (e/t)d,\\
0 & \text{otherwise},
\end{cases}
\qquad e\in[1,t].
$$

Figure 2 and the surrounding text begin with only the diagonal. Eq. (7) forms $A_e^*=A_e\odot GM_e$.

**Released code**

[`quantize/affinequant.py` lines 221–239](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L221-L239) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
            for epochs in range(args.epochs):
                loss_list = []
                norm_list = []

                # gradual mask
                qkvmask_num = int((lm.model.config.hidden_size-1)/(args.epochs-1)*epochs)+1
                fc1mask_num = int((lm.model.config.hidden_size/lm.model.config.num_attention_heads-1)/(args.epochs-1)*epochs)+1
                
                values = torch.tensor([1 for i1 in range(qlayer.self_attn.q_proj.weight.data.size(1))]).cuda()
                maskqkv = torch.zeros(qlayer.self_attn.q_proj.weight.data.size(1), qlayer.self_attn.q_proj.weight.data.size(1)).cuda()
                for i1 in range(qkvmask_num):
                    if i1 == 0:
                        mask1 = torch.diag(values[:len(values)-i1], i1)
                        mask2 = torch.diag(values[:len(values)-i1], -i1)
                    else:
                        mask1 = torch.diag(args.sf*values[:len(values)-i1], i1)
                        mask2 = torch.diag(args.sf*values[:len(values)-i1], -i1)
                    maskqkv = maskqkv + mask1 + mask2
                maskqkv = maskqkv - torch.eye(qlayer.self_attn.q_proj.weight.data.size(1)).cuda()
```

For $T>1$ and zero-based epoch $k=0,\ldots,T-1$, compute `int((H-1)/(T-1)*k)+1` in exactly that order. Loop offsets from zero through this count minus one. Add both signed diagonals, then subtract the identity once because offset zero was counted twice. The matrix has value 1 along the center, `sf` on admitted nonzero offsets and zero outside. Both norm matrices use this same mask, even for the MLP. A vector branch does not apply it. An epoch count of one would divide by zero.

In exact arithmetic the largest offset is $\lfloor(H-1)k/(T-1)\rfloor$. Python divides before multiplying. For $H=4096,T=20,k=19$ the intermediate is $4094.9999999999995$, so the count is 4095 and the two opposite corners are still excluded. This matters for interpreting the last mask even when those entries have remained zero.

**Comparison** · **Matches Figure 2 and Eq. (7), differs from the literal clock in Eq. (6).** The first code epoch has radius zero. The printed rule at $e=1$ allows distances through $\lfloor d/t\rfloor$. They can expose different coefficients throughout training.

### 15. Restrict the attention transforms to single heads

**Main body**

§3.2, pp. 5–6, Eqs. (6)–(7) and the text after Fig. 3 apply the gradual mask separately within attention heads.

**Released code**

[`quantize/affinequant.py` line 227](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L227) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
                fc1mask_num = int((lm.model.config.hidden_size/lm.model.config.num_attention_heads-1)/(args.epochs-1)*epochs)+1
```

[`quantize/affinequant.py` lines 241–260](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L241-L260) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
                if "opt" in args.net.lower():
                    maskfc = torch.zeros([qlayer.self_attn.out_proj.weight.data.size(0), qlayer.self_attn.out_proj.weight.data.size(1)]).cuda()
                    head_size = qlayer.self_attn.out_proj.weight.data.size(0)//lm.model.config.num_attention_heads
                elif "llama" in args.net.lower():
                    maskfc = torch.zeros([qlayer.self_attn.o_proj.weight.data.size(0), qlayer.self_attn.o_proj.weight.data.size(1)]).cuda()
                    head_size = qlayer.self_attn.o_proj.weight.data.size(0)//lm.model.config.num_attention_heads
                
                values1 = torch.tensor([1 for i1 in range(head_size)]).cuda()
                ones = torch.zeros(head_size, head_size).cuda()
                for i1 in range(fc1mask_num):
                    if i1 == 0:
                        mask1 = torch.diag(values1[:len(values1)-i1], i1)
                        mask2 = torch.diag(values1[:len(values1)-i1], -i1)
                    else:
                        mask1 = torch.diag(args.sf*values1[:len(values1)-i1], i1)
                        mask2 = torch.diag(args.sf*values1[:len(values1)-i1], -i1)
                    ones = ones + mask1 + mask2
                ones = ones - torch.eye(head_size).cuda()
                for i1 in range(lm.model.config.num_attention_heads):
                    maskfc[i1*head_size:(i1+1)*head_size, i1*head_size:(i1+1)*head_size] = ones
```

Use the same offset construction with width $D=H/h$. Place one copy of the resulting $D\times D$ band in each diagonal head block of an otherwise zero mask. Each head has its own learned coefficients under an identical mask. `maskfc` applies to the V/output transform and, in matrix mode, Q/K. It never permits cross-head coefficients. `fc1mask_num` counts diagonals for these attention matrices despite the name. The hidden-width norm mask remains distinct.

**Comparison** · **Matches head separation.** The epoch convention is the code convention above. The head mask does not constrain the shared transform feeding the Q/K/V projections from the residual stream.

### 16. Start a minibatch and threshold the raw transform parameters

**Main body**

§3.2, Eqs. (5)–(7) motivate and apply a mask. The main body does not prescribe an entrywise magnitude threshold, a row projection or a batch sampling order. §3.1 discusses a row normalization interpretation, without specifying it as an optimization step.

**Released code**

[`quantize/affinequant.py` lines 77–82](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L77-L82) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    if args.deactive_amp and args.epochs>0:
        dtype = torch.float
        traincast = nullcontext
    else:
        dtype = args.dtype
        traincast = torch.cuda.amp.autocast
```

[`quantize/affinequant.py` lines 262–267](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L262-L267) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
                for j in range(args.nsamples//args.batch_size):  
                    index = j * args.batch_size
                    # obtain output of quantization model
                    with traincast():
                        qlayer.smooth_and_quant_temporary(lm.model.config.num_attention_heads, maskqkv, maskfc, use_matrix=use_matrix, use_ln_matrix=use_ln_matrix)
                        quant_out = qlayer(quant_inps[index:index+args.batch_size,], attention_mask=attention_mask_batch,position_ids=position_ids)[0]
```

[`models/int_llama_layer.py` line 15](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L15) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
from models.transformation import *
```

[`models/int_opt_layer.py` lines 10–11](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L10-L11) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
from models.models_utils import truncate_number
from models.transformation import *
```

[`models/transformation.py` lines 5–20](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/transformation.py#L5-L20) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
class TruncateFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, threshold):
        truncated_tensor = input.clone()
        truncated_tensor[truncated_tensor.abs() < threshold] = truncated_tensor[truncated_tensor.abs() < threshold].sign() * threshold
        return truncated_tensor
        

    @staticmethod
    def backward(ctx, grad_output):
        grad_input = grad_output.clone()
        return grad_input, None

def truncate_number(number, threshold=1e-2):
    # avoid overflow with AMP training
    return TruncateFunction.apply(number, threshold)
```

[`models/int_llama_layer.py` lines 282–296](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L282-L296) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def smooth_and_quant_temporary(self, num_heads, maskqkv, maskfc, use_matrix=False, use_ln_matrix=False):
        if self.let:
            with torch.no_grad():
                for name, module in self.named_parameters():
                    if "smooth_scale" in name:
                        module.data = truncate_number(module)
            smooth_ln_fcs_temporary(self.input_layernorm,[self.self_attn.q_proj, self.self_attn.k_proj, self.self_attn.v_proj],
                                    self.qkv_smooth_scale, maskqkv,self.qkv_smooth_shift,use_ln_matrix=use_ln_matrix)
            smooth_ln_fcs_temporary(self.post_attention_layernorm,[self.mlp.up_proj,self.mlp.gate_proj],
                                    self.fc1_smooth_scale, maskqkv,self.fc1_smooth_shift,use_ln_matrix=use_ln_matrix)
            smooth_fc_fc_temporary(self.self_attn.v_proj,self.self_attn.o_proj,
                                self.out_smooth_scale, num_heads, maskfc,self.out_smooth_shift)
            smooth_q_k_temporary(self.self_attn.q_proj, self.self_attn.k_proj, maskfc,
                                self.qkt_smooth_scale, use_matrix= use_matrix)
            self.mlp.down_proj.temp_weight = self.mlp.down_proj.weight
```

[`models/int_opt_layer.py` lines 359–374](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L359-L374) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def smooth_and_quant_temporary(self, num_heads, maskqkv, maskfc, maskqkv_1=None, maskfc_1=None, use_matrix=False, use_ln_matrix=False):
        
        if self.let:
            with torch.no_grad():
                for name, module in self.named_parameters():
                    if "smooth_scale" in name:
                        module.data = truncate_number(module)
            smooth_ln_fcs_temporary(self.self_attn_layer_norm,[self.self_attn.q_proj, self.self_attn.k_proj, self.self_attn.v_proj],
                                    self.qkv_smooth_scale, maskqkv, self.qkv_smooth_shift,use_ln_matrix=use_ln_matrix)
            smooth_ln_fcs_temporary(self.final_layer_norm,[self.fc1],
                                    self.fc1_smooth_scale, maskqkv, self.fc1_smooth_shift,use_ln_matrix=use_ln_matrix)
            smooth_fc_fc_temporary(self.self_attn.v_proj,self.self_attn.out_proj,
                                self.out_smooth_scale, num_heads, maskfc, self.out_smooth_shift)
            smooth_q_k_temporary(self.self_attn.q_proj, self.self_attn.k_proj, maskfc,
                                self.qkt_smooth_scale, use_matrix= use_matrix)
            self.fc2.temp_weight = self.fc2.weight
```

Reuse the same contiguous slices in the same order every epoch. Integer division drops an incomplete last batch. Under the released settings the training context is CUDA autocast with the default FP16 target for eligible operations. FP32 parameter storage does not force every matrix product to use FP32. The supplied defaults give one update attempt per window. Inside autocast, mutate each raw `smooth_scale` before constructing any temporary tensors. A value with $0<|x|<0.01$ becomes $0.01\operatorname{sign}(x)$, exact zero stays zero, and larger entries are unchanged. This includes off-diagonals, vectors and Q/K. The assignment to `.data` occurs without gradient tracking. The custom backward method does not differentiate through that reassignment. The wildcard import in OPT selects the helper from `models/transformation.py`.

Apply the two norm transformations first, then V/output and then Q/K. Reset down or fc2 to the original weight. Each minibatch starts from the original block weights, avoiding cumulative refolding.

**Comparison** · **Code addition.** An admitted tiny nonzero coefficient can jump to a magnitude of $0.01\,\text{sf}$ in the effective matrix. This operation checks neither the row sums in Eq. (5) nor a condition number. The remaining code calls an ordinary inverse without a fallback.

### 17. Shift a normalization output and compensate every consuming linear

**Main body**

§3.1, Eq. (4) replaces the activation, weight and bias by $(X-\delta)A^{-1}$, $Q_n(AW)$ and $b+\delta W$. §3.3 describes merging a diagonal transform with normalization parameters.

**Released code**

[`models/transformation.py` lines 24–56](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/transformation.py#L24-L56) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
def smooth_ln_fcs_temporary(ln, fcs, scales, mask, shifts, use_ln_matrix=False):
    ln.use_temporary_parameter = True
    if not isinstance(fcs, list):
        fcs = [fcs]
    if use_ln_matrix:
        if hasattr(ln, 'bias') and ln.bias is not None:
            ln.temp_bias = (ln.bias - shifts)
        else:
            ln.temp_bias = (-1*shifts)

        mask = mask.to(scales.device)

        ln.temp_weight = ln.weight
        ln.c_inverse = (scales.mul(mask)).inverse()
        # ln.c_inverse = scales.inverse()
    else:
        if hasattr(ln, 'bias') and ln.bias is not None:
            ln.temp_bias = (ln.bias - shifts) / scales
        else:
            ln.temp_bias = (-1*shifts)/ scales

        ln.temp_weight = ln.weight / scales

    for fc in fcs:
        fc.use_temporary_parameter = True
        if hasattr(fc, 'bias') and fc.bias is not None:
            fc.temp_bias = fc.bias + fc.weight@shifts
        else:
            fc.temp_bias = fc.weight@shifts
        if use_ln_matrix:
            fc.temp_weight = fc.weight.matmul((scales.mul(mask)).t())
        else:
            fc.temp_weight = fc.weight * scales.view(1,-1)
```

Apply this helper twice with distinct parameters. For Llama the consumer lists are [Q, K, V] and [up, gate]. For OPT they are [Q, K, V] and [fc1]. Write the normalized output before transformation as $X=\widehat X\odot g+c$, with $c=0$ for a missing bias.

In matrix mode form $A=S\odot M_H$, keep gain $g$, set bias to $c-\delta$ and retain $A^{-1}$ for right multiplication in the norm forward. For a vector $s$, set gain to $g/s$ and bias to $(c-\delta)/s$ with no inverse buffer. Each consumer gets the original $b+U\delta^\top$ or a newly created $U\delta^\top$ if biasless. Its temporary stored weight is $UA^\top$ for a matrix, or $U$ with input columns scaled by $s$. The bias correction uses the original $U$ before its columns change. Quantization waits until all transforms have been composed.

**Comparison** · **Matches Eq. (4) on a norm feeding these linears.** Transposition converts $AW$ to $UA^\top$. The matrix path leaves an explicit inverse in the norm. The diagonal path absorbs it into gain and bias.

### 18. Move the V transform through the attention sum into the output projection

**Main body**

§3.1, Eq. (4) supplies the affine cancellation identity. §3.2 specifies headwise masking and §3.3 describes merging. The main body gives no separate V/output equation, bias order or composition rule.

**Released code**

[`models/transformation.py` lines 59–78](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/transformation.py#L59-L78) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
def smooth_fc_fc_temporary(fc1, fc2, scales, num_heads, mask, shifts=None):
    # only support for v_proj and out_proh now.
    fc1.use_temporary_parameter = True
    fc2.use_temporary_parameter = True

    mask = mask.to(scales.device)

    if hasattr(fc1, 'temp_weight'):
        fc1.temp_bias = fc1.temp_bias - shifts
        fc1.temp_bias = fc1.temp_bias.matmul((scales.mul(mask)).inverse())
        fc1.temp_weight = (scales.mul(mask)).inverse().t().matmul(fc1.temp_weight)
    else:
        fc1.temp_bias = fc1.bias.matmul((scales.mul(mask)).inverse())
        fc1.temp_weight = (scales.mul(mask)).inverse().t().matmul(fc1.weight)
    
    if hasattr(fc2, 'bias') and fc2.bias is not None:
        fc2.temp_bias = fc2.bias + fc2.weight@shifts
    else:
        fc2.temp_bias = fc2.weight@shifts
    fc2.temp_weight = fc2.weight.matmul((scales.mul(mask)).t())
```

Let $C=S_{\rm out}\odot M_{\rm head}$ and let $\rho$ denote the output-boundary shift. V already has the norm-compensated temporary weight $U'_V$ and bias $b'_V$. The active branch computes $C^{-\top}U'_V$ and $(b'_V-\rho)C^{-1}$. Thus each token becomes $(V-\rho)C^{-1}$. Output uses $U_O C^\top$ and $b_O+U_O\rho^\top$, with a new bias if needed. The preceding norm transformation guarantees `temp_weight` exists, so the alternate V branch is bypassed.

Within a head, a fixed attention matrix $P$ acts on tokens and $C$ acts on channels. If $P\mathbf 1=\mathbf 1$, then $P[(V-\mathbf 1\rho)C^{-1}]C+\mathbf 1\rho=PV$. This identity concerns unrounded values at fixed $P$.

**Comparison** · **Consistent under the stated conditions.** The shift is removed from V before the inverse and restored once in output bias. Head separation and unit probability row sums are essential to that cancellation.

### 19. Pair Q and K before positional encoding

**Main body**

§3.1, Eq. (2) describes cancellation of a matrix and its inverse. §3.2 specifies separate head masks. The main body gives no paired Q/K formulas or condition for moving a basis through rotary position encoding.

**Released code**

[`models/transformation.py` lines 81–93](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/transformation.py#L81-L93) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
def smooth_q_k_temporary(q_proj, k_proj, maskfc, scales, use_matrix= False):
    q_proj.use_temporary_parameter = True
    k_proj.use_temporary_parameter = True
    if not use_matrix:
        q_proj.temp_weight = q_proj.temp_weight/scales.view(-1,1)
        q_proj.temp_bias = q_proj.temp_bias/scales.view(-1)
        k_proj.temp_weight = k_proj.temp_weight*scales.view(-1,1)
        k_proj.temp_bias = k_proj.temp_bias*scales.view(-1)
    else:
        q_proj.temp_weight = (scales.mul(maskfc)).inverse().t().matmul(q_proj.temp_weight)
        q_proj.temp_bias = q_proj.temp_bias.matmul((scales.mul(maskfc)).inverse())
        k_proj.temp_weight = scales.mul(maskfc).matmul(k_proj.temp_weight)
        k_proj.temp_bias = k_proj.temp_bias.matmul(scales.mul(maskfc).t())
```

[`models/int_llama_layer.py` lines 117–125](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L117-L125) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states =self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
```

With vectors, divide Q’s stored output rows and bias by $s$, multiply K’s rows and bias by $s$. With $R=S_{\rm qkt}\odot M_{\rm head}$, left-multiply the already compensated Q weight by $R^{-\top}$ and K weight by $R$. Their row biases multiply on the right by $R^{-1}$ and $R^\top$, respectively. Both paths therefore give row features $qR^{-1},kR^\top$ with $R=\operatorname{diag}(s)$ in vector mode.

Without position rotations their inner product is unchanged. For Llama let $T_p,T_r$ denote row-vector rotations at positions $p,r$ and $D_{pr}=T_pT_r^\top$. The score before rounding and head scaling becomes

$$
qR^{-1}D_{pr}Rk^\top
\quad\text{in place of}\quad
qD_{pr}k^\top .
$$

Equality for all $q,k$ at that pair of positions requires $RD_{pr}=D_{pr}R$. Equal positions hide the distinction. Even a diagonal $R$ can fail this test if the two coordinates of a rotary pair have different scales.

**Comparison** · **Conditional agreement.** The pre-rotation dot product cancels exactly in real arithmetic. Llama applies RoPE after these transformed projections. The code does not enforce commutation, so the positional score can change before quantization. OPT has no intervening rotary operation.

## Quantization

### 20. Round every temporary weight after composition

**Main body**

§3.1, Eqs. (2) and (4) quantize the transformed weight $AW$. §4.1, p. 8 excludes an affine change of basis between the two MLP linear stages because the nonlinearity intervenes.

**Released code**

[`models/int_llama_layer.py` lines 296–310](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L296-L310) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
            self.mlp.down_proj.temp_weight = self.mlp.down_proj.weight
        else:
            for name, module in self.named_modules():
                if isinstance(module, QuantLinear):
                    module.temp_weight = module.weight
        # quant
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                if hasattr(module, "temp_weight"):
                    module.temp_weight = module.weight_quantizer(module.temp_weight)
                else:
                    module.temp_weight = module.weight_quantizer(module.weight)
                if not hasattr(module, "temp_bias"):
                    module.temp_bias = module.bias
                module.use_temporary_parameter=True
```

[`models/int_opt_layer.py` lines 374–388](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L374-L388) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
            self.fc2.temp_weight = self.fc2.weight
        else:
            for name, module in self.named_modules():
                if isinstance(module, QuantLinear):
                    module.temp_weight = module.weight
        # quant
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                if hasattr(module, "temp_weight"):
                    module.temp_weight = module.weight_quantizer(module.temp_weight)
                else:
                    module.temp_weight = module.weight_quantizer(module.weight)
                if not hasattr(module, "temp_bias"):
                    module.temp_bias = module.bias
                module.use_temporary_parameter=True
```

For each `QuantLinear` take the fully composed temporary weight when present. The down projection or fc2 uses a fresh reference to the original weight as its quantizer input. Round and decode it too. Supply the original bias where no transform has assigned a temporary bias. Activate the temporary pair for the forward pass. The only path through `else` at the outer level would have `let` disabled, which none of the scripts do.

**Comparison** · **Matches the transform-then-quantize order.** Excluding the inner MLP transform leaves that second linear subject to ordinary weight quantization and learned clipping.

### 21. Choose the reduction axes and clip the extrema

**Main body**

§3.1, Eq. (1) takes a step and offset as given. The main body does not specify how they are estimated for each tensor. §3.2, Fig. 3 identifies the group size in a grouped example.

**Released code**

[`quantize/quantizer.py` lines 108–120](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/quantizer.py#L108-L120) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def forward(self, x: torch.Tensor):
        if self.n_bits >= 16 or not self.enable:
            return x
        if self.metric == "fix0to1":
            return x.mul_(2**self.n_bits-1).round_().div_(2**self.n_bits-1)

        if self.dynamic_method == "per_token" or self.dynamic_method == "per_channel":
            self.per_token_dynamic_calibration(x)
        else:
            raise NotImplementedError()   

        x_dequant = self.fake_quant(x, self.scale, self.round_zero_point)
        return x_dequant
```

[`quantize/quantizer.py` lines 122–135](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/quantizer.py#L122-L135) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def per_token_dynamic_calibration(self, x):
        if self.group_size:
            if self.deficiency == 0:
                x = x.reshape(-1,self.group_size)
            else:
                pad_zeros = torch.zeros((x.shape[0],self.deficiency),dtype=x.dtype,device=x.device)
                x = torch.cat((x,pad_zeros),dim=1)
                x = x.reshape(-1,self.group_size)
        reduce_shape = [-1]
        xmin = x.amin(reduce_shape, keepdim=True)
        xmax =  x.amax(reduce_shape, keepdim=True)
        if self.lwc:
            xmax = self.sigmoid(self.upbound_factor)*xmax
            xmin = self.sigmoid(self.lowbound_factor)*xmin
```

At 16 or more bits, or when disabled, return the exact input. This happens before the `fix0to1` branch, so the probability quantizer never applies that branch in these scripts. Otherwise fit a fresh grid every call. Both dynamic methods reduce the last dimension with a retained singleton axis. Grouping first reshapes a padded or divisible weight to $[-1,g]$ in row-major order.

| Operand | Shape at calibration of the grid | One range for |
|---|---|---|
| Stored linear weight | $[m,d]$ | Each output row |
| Grouped weight | $[m\lceil d/g\rceil,g]$ | Each contiguous group within a row |
| Linear input | $[\ldots,d]$ | Each token, across input features |
| Llama Q, K or V at an attention product | $[B,h,S,D]$ or cached length in place of $S$ | Each batch, head and token |

Let $\ell=\min x$ and $u=\max x$ over that slice. With learned clipping replace them by $\ell'=\sigma(l)\ell$ and $u'=\sigma(r)u$ independently. The release scales the endpoints used to fit the grid. It does not clamp the incoming tensor to those endpoints first. Activation slices use unmodified extrema.

**Comparison** · **Code choice.** The named weight and activation modes share the reduction code. Layout, optional grouping and learned factors determine which elements share a grid.

### 22. Compute the step and rounded zero point

**Main body**

§3.1, Eq. (1) defines the use of $\Delta$ and $zp$. The main body supplies no range floor, zero-point clamp, signedness convention for offsets or degenerate-range remedy.

**Released code**

[`quantize/quantizer.py` line 10](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/quantizer.py#L10) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
CLIPMIN = 1e-5
```

[`quantize/quantizer.py` lines 136–147](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/quantizer.py#L136-L147) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        if self.symmetric:
            abs_max = torch.max(xmax.abs(),xmin.abs())
            scale = abs_max / (2**(self.n_bits-1)-1)
            self.scale = scale.clamp(min=CLIPMIN, max=1e4)
            zero_point = (2**(self.n_bits-1)-1)*torch.ones_like(self.scale)
        else:
            range = xmax - xmin
            scale = range / (2**self.n_bits-1)
            self.scale = scale.clamp(min=CLIPMIN, max=1e4)
            self.scale = scale
            zero_point = -(xmin) / (self.scale)
        self.round_zero_point = zero_point.clamp(min=-1e4, max=1e4).round()
```

All shipped commands take the asymmetric branch. For $M=2^n-1$ it yields

$$
\Delta=(u'-\ell')/M,\qquad z=\operatorname{round}\!\left(\operatorname{clamp}(-\ell'/\Delta,-10^4,10^4)\right).
$$

The assignment on line 145 immediately replaces the clamped scale with its raw value. There is no enforced positive minimum or upper bound on the asymmetric step, no extension of the interval to include zero, and no restriction of $z$ to $[0,M]$. A constant activation row has zero step and can produce nonfinite values. Independently shrinking two same-sign extrema can also invert their order. There is no sorting or absolute value on the resulting asymmetric range. The optional symmetric weight branch keeps the clamp, divides the larger absolute endpoint by $2^{n-1}-1$, and sets $z=2^{n-1}-1$ before the common zero-point clamp.

**Comparison** · **Code choice.** Keeping the apparent first clamp in the asymmetric branch would change the release’s behavior on very small or large ranges. Ordinary rounding of $z$ also blocks the rounding gradient on this branch.

### 23. Encode, saturate and decode with the sample-rounding gradient

**Main body**

§3.1, Eq. (1), p. 4 defines

$$
Q_n(x)=\Delta\Big[\operatorname{clamp}\big(\operatorname{round}(x/\Delta)+zp,\,0,\,2^n-1\big)-zp\Big].
$$

The main body does not define the backward rule for rounding.

**Released code**

[`quantize/quantizer.py` lines 43–45](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/quantizer.py#L43-L45) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.n_bits = n_bits
        self.qmin = 0
        self.qmax = 2 ** (n_bits) - 1
```

[`quantize/quantizer.py` lines 15–19](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/quantizer.py#L15-L19) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
def round_ste(x: torch.Tensor):
    """
    Implement Straight-Through Estimator for rounding operation.
    """
    return (x.round() - x).detach() + x
```

[`quantize/quantizer.py` lines 84–105](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/quantizer.py#L84-L105) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def fake_quant(self, x, scale, round_zero_point):
        if self.deficiency > 0:
            pad_zeros = torch.zeros((x.shape[0],self.deficiency),dtype=x.dtype,device=x.device)
            x = torch.cat((x,pad_zeros),dim=1)
        
        if self.group_size:
            assert len(x.shape)==2, "only support linear layer now"
            dim1, dim2 = x.shape
            x = x.reshape(-1, self.group_size)
        x_int = round_ste(x / scale)
        if round_zero_point is not None:
            x_int = x_int.add(round_zero_point)
        x_int = x_int.clamp(self.qmin, self.qmax)
        x_dequant = x_int
        if round_zero_point is not None:
            x_dequant = x_dequant.sub(round_zero_point)
        x_dequant = x_dequant.mul(scale)
        if self.group_size:
            x_dequant = x_dequant.reshape(dim1, dim2)
        if self.deficiency > 0:
            x_dequant = x_dequant[:,:-self.deficiency]
        return x_dequant
```

Use the same grouping and optional right padding as in range estimation. Form the rounded normalized sample with the exact detach expression. Add $z$, saturate to the inclusive unsigned interval, subtract $z$, then multiply by the step. Restore the two-dimensional shape and drop any padding. `round` uses PyTorch’s nearest-even tie handling. The straight-through expression has derivative 1 with respect to its input, while the clamp still blocks gradients outside the code interval. Gradients can also flow through the step, extrema and sigmoid factors. The returned values are floating point.

**Comparison** · **Matches Eq. (1) in forward operator order.** The inclusive interval has $2^n$ possible codes, despite the $2^n-1$ level count in the Fig. 1 caption. The rounding surrogate is supplied by the code.

## Decoder forward

### 24. Execute the linear and matrix-product wrappers

**Main body**

§3.1, Eq. (4) explicitly applies $Q_n$ to the transformed weight. §3.3 covers joint quantization without an operand-by-operand sequence.

**Released code**

[`quantize/int_linear.py` lines 24–26](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/int_linear.py#L24-L26) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.fwd_kwargs = dict()
        self.fwd_func = F.linear
        self.register_buffer('weight',org_module.weight)
```

[`quantize/int_linear.py` lines 48–69](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/int_linear.py#L48-L69) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def forward(self, input: torch.Tensor):
        if self.use_temporary_parameter:
            weight = self.temp_weight
            bias = self.temp_bias
        elif self.use_weight_quant:
            weight = self.weight_quantizer(self.weight)
            bias = self.bias
        else:
            weight = self.weight
            bias = self.bias

        if self.use_act_quant and not self.disable_input_quant:
            input = self.act_quantizer(input)
        
        out = self.fwd_func(input, weight, bias, **self.fwd_kwargs)


        return out

    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
```

[`quantize/int_matmul.py` lines 19–24](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/int_matmul.py#L19-L24) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.i_cluster_counts = None
        self.x1_quantizer = UniformAffineQuantizer(**x1_quant_params)
        self.x2_quantizer = UniformAffineQuantizer(**x2_quant_params)
        self.matmul_func = matmul_func

        self.disable_act_quant = disable_act_quant
```

[`quantize/int_matmul.py` lines 27–43](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/int_matmul.py#L27-L43) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant

    def quant_x1(self, x1):
        if self.use_act_quant:
            x1 = self.x1_quantizer(x1)
        return x1

    def quant_x2(self, x2):
        if self.use_act_quant:
            x2 = self.x2_quantizer(x2)
        return x2

    def forward(self, x1, x2):
        out = self.matmul_func(x1, x2)
        return out
```

The reference uses stored original tensors. During fitting the temporary branch has priority. After folding the stored weight already contains decoded grid values. The driver keeps `use_weight_quant` false, so the final forward does not fit a new weight grid. In the student or final model, quantize the incoming last-axis slice if enabled, then evaluate the ordinary floating linear with the selected bias. Attention calls the two operand quantizers explicitly before its product. The product wrapper itself only dispatches the multiplication.

**Comparison** · **Matches the weight operation.** In W4A4 each receiving linear additionally rounds its input, and attention has separate operand rounding. In A16 both kinds of activation calls are identities.

### 25. Evaluate the two Llama RMS normalizations

**Main body**

§3.1, Eq. (4) requires $(X-\delta)A^{-1}$. §3.3 describes absorbing a diagonal transform into normalization. The main body gives no RMS reduction or cast order.

**Released code**

[`models/int_llama_layer.py` lines 213–214](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L213-L214) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.input_layernorm = AffineLlamaRMSNorm(ori_layer.input_layernorm,eps=ori_layer.input_layernorm.variance_epsilon)
        self.post_attention_layernorm = AffineLlamaRMSNorm(ori_layer.post_attention_layernorm,eps=ori_layer.post_attention_layernorm.variance_epsilon)
```

[`quantize/affine_norm.py` lines 55–59](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affine_norm.py#L55-L59) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.register_buffer('weight',ori_norm.weight)
        self.bias = None
        self.variance_epsilon = eps
        self.use_temporary_parameter = False
        self.register_buffer('c_inverse',None)
```

[`quantize/affine_norm.py` lines 62–87](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affine_norm.py#L62-L87) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def forward(self, hidden_states):
        # import pdb;pdb.set_trace()
        input_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float64 if input_dtype == torch.float64 else torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.use_temporary_parameter:
            weight = self.temp_weight
            bias = self.temp_bias
        else:
            weight = self.weight
            bias = self.bias if hasattr(self, 'bias') else None

        if bias is not None:
            out = (weight * hidden_states+bias).to(input_dtype)
        else:
            out = (weight * hidden_states).to(input_dtype)

        if self.c_inverse is not None and out.dtype is torch.float64:
            out = out.matmul(self.c_inverse)
        elif self.c_inverse is not None and out.dtype is torch.float16:
            out = out.type_as(self.c_inverse).matmul(self.c_inverse).half()
        elif self.c_inverse is not None and out.dtype is torch.bfloat16:
            out = out.type_as(self.c_inverse).matmul(self.c_inverse).bfloat16()
        elif self.c_inverse is not None and out.dtype is torch.float32:
            out = out.matmul(self.c_inverse)
        return out
```

Compute the last-axis mean of squares in float32 unless the input is float64. Multiply the original hidden state by the reciprocal square root after adding the original layer’s epsilon. Apply the selected gain and any bias, then cast back to the input dtype. With a matrix transform, right-multiply this result by the stored inverse. For FP16 or BF16 the code first converts the norm result to the inverse’s dtype and then converts the product back. The controller’s autocast context also applies during fitting. The same formula runs at the two residual boundaries with separate fitted parameters.

**Comparison** · **Matches the algebra.** The joint-quantization scripts use folded gains and biases only. A matrix at this boundary retains a forward multiplication by `c_inverse`, including after the permanent fold.

### 26. Project Llama Q, K and V, rotate and assemble the cache

**Main body**

§3.2 discusses per-head transforms. §3.1, Eq. (4) leaves the block internals abstract. The main body does not specify positional rotation, cache layout, repetition or the order of K/V rounding.

**Released code**

[`models/int_llama_layer.py` line 10](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L10) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding,apply_rotary_pos_emb,LlamaRMSNorm,repeat_kv
```

[`models/int_llama_layer.py` lines 57–62](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L57-L62) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
```

[`models/int_llama_layer.py` line 70](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L70) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.rotary_emb = copy.deepcopy(org_module.rotary_emb)
```

[`models/int_llama_layer.py` lines 117–139](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L117-L139) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        query_states = self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)
        key_states =self.k_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = self.v_proj(hidden_states).view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
            kv_seq_len += past_key_value[0].shape[-2]
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)


        # [bsz, nh, t, hd]

        if past_key_value is not None:
            # reuse k, v, self_attention
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        past_key_value = (key_states, value_states) if use_cache else None

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
```

Project the normalized input with the three linears and reshape to $[B,h,S,D]$ for Q and $[B,h_{kv},S,D]$ for K and V. Use the original rotary module copied from the model. Its requested length is the incoming length plus cached length. Apply the Transformers 4.35.2 rotary helper to current Q and K with the supplied positions. For ordinary Llama RoPE this uses the model’s cosine and sine tables and a half-rotation $[x_1,x_2]\mapsto[-x_2,x_1]$ across the two halves of each head. For either input $v$, use $v\odot\cos_p+[-v_2,v_1]\odot\sin_p$ at the supplied position $p$. The original model supplies the frequencies and any scaling convention.

Concatenate past rotated K and past V along sequence dimension 2. When caching is requested, return these concatenations before repeating heads or applying the matrix-product quantizers. Repeat K and V heads by $h/h_{kv}$ for the products. During calibration no previous cache is supplied. The presence of `repeat_kv` does not establish support for fitting arbitrary grouped-query models. The earlier transforms use Q-width scales and a square output-width mask even when K/V would be narrower.

**Comparison** · **Code choice.** The cached tensors include the effect of quantized linears but have not passed through the attention operand quantizers. Reusing rounded, head-repeated K/V as the cache changes that representation.

### 27. Compute Llama masked attention and the output projection

**Main body**

§3.1, Eq. (1) supplies the scalar rounding map and Eq. (4) refers to the entire block. §3.2 supplies the head partition. The main body does not specify the softmax dtype, mask floor or which attention operands are quantized.

**Released code**

[`models/int_llama_layer.py` lines 141–143](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L141-L143) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        query_states = self.qkt_matmul.quant_x1(query_states)
        key_states = self.qkt_matmul.quant_x2(key_states)
        attn_weights = self.qkt_matmul(query_states, key_states.transpose(2, 3)) / math.sqrt(self.head_dim)
```

[`models/int_llama_layer.py` lines 151–166](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L151-L166) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights + attention_mask
            attn_weights = torch.max(attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min))

        # upcast attention to fp32
        if attn_weights.dtype == torch.float16:
            attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        else:
            attn_weights = nn.functional.softmax(attn_weights, dim=-1)
        attn_weights = self.pv_matmul.quant_x1(attn_weights)
        value_states = self.pv_matmul.quant_x2(value_states)
        attn_output = self.pv_matmul(attn_weights, value_states)
```

[`models/int_llama_layer.py` lines 174–182](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L174-L182) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value
```

Apply the Q and K quantizers **before** transposing K. Multiply over the head width and divide the product by $\sqrt D$. Add the broadcastable $[B,1,S,S_{\rm kv}]$ additive mask, if present, and floor at the smallest finite value of the resulting dtype. For FP16 scores take last-axis softmax in float32 and cast to the query dtype, otherwise call softmax directly. Pass probabilities through the 16-bit bypass and V through the activation grid. Compute $PV$, transpose the head and query axes, reshape to $[B,S,H]$ and call the output linear. Its input quantizer now sees a whole concatenated token.

**Comparison** · **Code choice.** Each pre-product Q/K/V range spans $D$ features. The following output-projection input range spans $H$ features. Quantizing after K transposition would instead reduce over positions.

### 28. Finish the Llama block with both residual additions

**Main body**

§3.1, Eq. (4) uses the output of the whole transformer block. §4.1 excludes the affine transform across the nonlinear MLP interior.

**Released code**

[`models/int_llama_layer.py` lines 238–262](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L238-L262) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)


        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        

        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
```

[`models/int_llama_layer.py` lines 42–45](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L42-L45) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.act_fn = ACT2FN[hidden_act]

    def forward(self, x):
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
```

[`models/int_llama_layer.py` lines 264–270](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L264-L270) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs        
```

Save the block input $x$. Form $y=x+\operatorname{Attn}(\operatorname{Norm}_1(x))$. With $z=\operatorname{Norm}_2(y)$, return

$$
y+\operatorname{down}\!\left(\operatorname{act}(\operatorname{gate}(z))\odot\operatorname{up}(z)\right).
$$

Use the checkpoint configuration’s hidden activation. Gate and up each receive the shared transformed input and have their own linear quantizer call. Down receives the product and runs its own input quantizer. The residual sums themselves are outside those quantizers. Component zero of the return tuple is always the final hidden state.

**Comparison** · **Matches the block objective and omitted inner transform.** The release specifies exactly where rounding occurs relative to the gating nonlinearity and the skip connections.

### 29. Use OPT LayerNorm at the configured residual boundaries

**Main body**

§3.1, Eq. (4) gives the norm-to-projection algebra and §3.3 discusses LayerNorm. The main body does not describe a pre-norm versus post-norm switch.

**Released code**

[`models/int_opt_layer.py` lines 239–252](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L239-L252) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.self_attn = QuantOPTAttention(
            org_module=ori_layer.self_attn,
            embed_dim=self.embed_dim,
            num_heads=config.num_attention_heads,
            dropout=config.attention_dropout,
            is_decoder=True,
            bias=config.enable_bias,
            args=args,
        )
        self.do_layer_norm_before = config.do_layer_norm_before
        self.dropout = config.dropout
        self.self_attn_layer_norm = AffineLayerNorm(
            ori_layer.self_attn_layer_norm
        )
```

[`quantize/affine_norm.py` lines 11–43](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affine_norm.py#L11-L43) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
class AffineLayerNorm(nn.Module):
    def __init__(self, ori_layer_norm) -> None:
        super().__init__()
        self.use_act_quant = True
        self.register_buffer('weight',ori_layer_norm.weight)
        if ori_layer_norm.bias is not None:
            self.register_buffer('bias',ori_layer_norm.bias)
        else:
            self.bias = None
        self.eps = ori_layer_norm.eps
        self.norm_func = nn.functional.layer_norm
        self.normalized_shape = ori_layer_norm.normalized_shape
        self.use_temporary_parameter = False
        self.register_buffer('c_inverse',None)

    def forward(self, x):
        if self.use_temporary_parameter:
            weight = self.temp_weight
            bias = self.temp_bias
        else:
            weight = self.weight
            bias = self.bias
        # import pdb;pdb.set_trace()
        out = self.norm_func(x,self.normalized_shape,weight, bias,eps=self.eps)
        if self.c_inverse is not None and out.dtype is torch.float64:
            out = out.matmul(self.c_inverse)
        elif self.c_inverse is not None and out.dtype is torch.float16:
            out = out.type_as(self.c_inverse).matmul(self.c_inverse).half()
        elif self.c_inverse is not None and out.dtype is torch.bfloat16:
            out = out.type_as(self.c_inverse).matmul(self.c_inverse).bfloat16()
        elif self.c_inverse is not None and out.dtype is torch.float32:
            out = out.matmul(self.c_inverse)
        return out
```

[`models/int_opt_layer.py` lines 296–314](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L296-L314) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        residual = hidden_states
        if self.do_layer_norm_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)
        # hidden_states = self.self_attn_layer_norm(hidden_states.float()).to(self.type)

        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            past_key_value=past_key_value,
            attention_mask=attention_mask,
            layer_head_mask=layer_head_mask,
            output_attentions=output_attentions,
        )

        hidden_states = nn.functional.dropout(hidden_states, p=0.0, training=False)

        hidden_states = residual + hidden_states

        if not self.do_layer_norm_before:
            hidden_states = self.self_attn_layer_norm(hidden_states)
```

For OPT substitute the original LayerNorm shape, epsilon, affine gain and bias into PyTorch layer normalization, using the temporary or permanent parameters. This centers the features and uses their population variance. Right-multiply by the stored inverse when present, with the same half/bfloat cast convention as above. The attention sublayer takes normalized input when `do_layer_norm_before` is true. Its output passes through dropout with probability zero before addition to the saved residual. When the flag is false the norm runs after the addition.

**Comparison** · **Conditional agreement.** The script’s transformation helper always pairs the attention norm with Q/K/V and the final norm with fc1. Exact local cancellation assumes each norm feeds those projections directly. In a post-norm configuration the helper still uses the same pairs, so that argument no longer applies.

### 30. Project, cache and multiply OPT attention operands

**Main body**

§3.2, Eqs. (6)–(7) describe headwise transforms. The main body does not specify the OPT score scaling, operand shapes or incremental self-attention path.

**Released code**

[`models/int_opt_layer.py` lines 42–43](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L42-L43) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        self.scaling = self.head_dim**-0.5
        self.is_decoder = is_decoder
```

[`models/int_opt_layer.py` lines 74–79](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L74-L79) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def _shape(self, tensor: torch.Tensor, seq_len: int, bsz: int):
        return (
            tensor.view(bsz, seq_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
            .contiguous()
        )
```

[`models/int_opt_layer.py` lines 95–97](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L95-L97) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        # get query proj
        query_states = self.q_proj(hidden_states) * self.scaling
        query_states = self.qkt_matmul.quant_x1(query_states)
```

[`models/int_opt_layer.py` lines 110–140](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L110-L140) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        elif past_key_value is not None:
            # reuse k, v, self_attention
            # bsz, seq_len, self.num_heads, self.head_dim -> bsz, self.num_heads, seq_len, self.head_dim
            key_states = self.k_proj(hidden_states)
            key_states = self.qkt_matmul.quant_x2(key_states)
            key_states = self._shape(key_states, -1, bsz)

            value_states = self.v_proj(hidden_states)
            value_states = self.pv_matmul.quant_x2(value_states)
            value_states = self._shape(value_states, -1, bsz)
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
        else:
            # self_attention
            key_states = self.k_proj(hidden_states)
            key_states = self.qkt_matmul.quant_x2(key_states)
            key_states = self._shape(key_states, -1, bsz)

            value_states = self.v_proj(hidden_states)
            value_states = self.pv_matmul.quant_x2(value_states)
            value_states = self._shape(value_states, -1, bsz)
        if self.is_decoder:
            past_key_value = (key_states, value_states)

        proj_shape = (bsz * self.num_heads, -1, self.head_dim)
        query_states = self._shape(query_states, tgt_len, bsz).view(*proj_shape)
        key_states = key_states.view(*proj_shape)
        value_states = value_states.view(*proj_shape)

        src_len = key_states.size(1)
        attn_weights = self.qkt_matmul(query_states, key_states.transpose(1, 2))
```

[`models/int_opt_layer.py` lines 148–168](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L148-L168) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, tgt_len, src_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, tgt_len, src_len)}, but is {attention_mask.size()}"
                )
            attn_weights = (
                attn_weights.view(bsz, self.num_heads, tgt_len, src_len)
                + attention_mask
            )
            attn_weights = torch.max(
                attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min)
            )
            attn_weights = attn_weights.view(bsz * self.num_heads, tgt_len, src_len)

        # upcast to fp32 if the weights are in fp16. Please see https://github.com/huggingface/transformers/pull/17437
        if attn_weights.dtype == torch.float16:
            attn_weights = nn.functional.softmax(
                attn_weights, dim=-1, dtype=torch.float32
            ).to(torch.float16)
        else:
            attn_weights = nn.functional.softmax(attn_weights, dim=-1)
```

[`models/int_opt_layer.py` lines 196–197](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L196-L197) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        attn_weights = self.pv_matmul.quant_x1(attn_weights)
        attn_output = self.pv_matmul(attn_weights, value_states)
```

[`models/int_opt_layer.py` lines 205–213](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L205-L213) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        attn_output = attn_output.view(bsz, self.num_heads, tgt_len, self.head_dim)
        attn_output = attn_output.transpose(1, 2)

        # Use the `embed_dim` from the config (stored in the class) rather than `hidden_state` because `attn_output` can be
        # partitioned aross GPUs when using tensor-parallelism.
        attn_output = attn_output.reshape(bsz, tgt_len, self.embed_dim)
        attn_output = self.out_proj(attn_output)

        return attn_output, attn_probs_reshaped, past_key_value
```

Use decoder self-attention with no cross-attention inputs and no head mask. Multiply the query by $D^{-1/2}$ before its operand quantizer. K and V also pass through their operand quantizers before the head split. Every shipped OPT command has A16, so these calls return their inputs. There is no RoPE. Shape K and V as $[B,h,S,D]$, append to the old tensors along dimension 2 if supplied, and capture the resulting decoder pair. Flatten batch and head axes for `bmm`. Compute $QK^\top$ without another scale, expose the head dimension for the additive mask and finite floor, then flatten it again. For half scores use float32 softmax and cast to half. Pass probabilities through the bypass, multiply by V, restore $[B,S,H]$, and apply `out_proj`.

**Comparison** · **Code choice.** The real-arithmetic score scaling agrees with division by $\sqrt D$ after the product. The OPT implementation scales Q earlier, which can change floating-point rounding. Its cache is formed after the operand calls.

### 31. Finish the OPT feed-forward path

**Main body**

§4.1 excludes a learned transform between the two MLP linears. §3.1, Eq. (4) compares completed block outputs.

**Released code**

[`models/int_opt_layer.py` lines 316–346](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L316-L346) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        # Fully Connected
        hidden_states_shape = hidden_states.shape
        hidden_states = hidden_states.reshape(-1, hidden_states.size(-1))
        residual = hidden_states

        # residual.add_(hidden_states.to(residual.dtype))
        if self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)
        # hidden_states = self.final_layer_norm(hidden_states.float()).to(self.type)

        
        hidden_states = self.fc1(hidden_states)
        hidden_states = F.relu(hidden_states)

        hidden_states = self.fc2(hidden_states)
        # hidden_states = nn.functional.dropout(hidden_states, p=self.dropout, training=self.training)

        hidden_states = (residual + hidden_states).view(hidden_states_shape)
        # residual.add_(hidden_states.to(residual.dtype))
        if not self.do_layer_norm_before:
            hidden_states = self.final_layer_norm(hidden_states)

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs
```

Flatten batch and token dimensions together and save the residual. In the pre-norm case apply the final LayerNorm before fc1. Evaluate fc1, ReLU and fc2 in that order. Add the residual and restore the original shape. In the post-norm case apply final LayerNorm only now. Use tuple component zero for reconstruction. The normal script path does not request attention maps.

**Comparison** · **Matches the exclusion.** Both OPT weights still receive their own fake quantization. The nonlinearity is explicitly ReLU in the wrapper.

## Optimization and folding

### 32. Evaluate the minibatch loss on the quantized prefix

**Main body**

§3.1, Eq. (4) uses a single squared block-output difference on a shared input. The adjacent prose calls the loss mean squared error. There is no second term in Eq. (4).

**Released code**

[`quantize/affinequant.py` line 147](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L147) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    loss_func = torch.nn.MSELoss()
```

[`quantize/affinequant.py` lines 262–278](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L262-L278) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
                for j in range(args.nsamples//args.batch_size):  
                    index = j * args.batch_size
                    # obtain output of quantization model
                    with traincast():
                        qlayer.smooth_and_quant_temporary(lm.model.config.num_attention_heads, maskqkv, maskfc, use_matrix=use_matrix, use_ln_matrix=use_ln_matrix)
                        quant_out = qlayer(quant_inps[index:index+args.batch_size,], attention_mask=attention_mask_batch,position_ids=position_ids)[0]
                        loss = loss_func(fp_inps[index:index+args.batch_size,], quant_out)
                        if args.aug_loss:
                            loss += loss_func(fp_inps_2[index:index+args.batch_size,], quant_out)
                    if not math.isfinite(loss.item()):
                        logger.info("Loss is NAN, stopping training")
                        pdb.set_trace()
                        
                    loss_list.append(loss.data)
                    optimizer.zero_grad()
                    norm = loss_scaler(loss, optimizer,parameters=qlayer.affine_parameters(use_shift))
                    norm_list.append(norm.data)
```

Write $Y_i=\widehat B_i(Z_i)$ and let $m$ count elements in a minibatch output. The effective objective for that slice is

$$
\mathcal L_i=
\frac{\|B_i(X_i)-Y_i\|_F^2}{m}
+\mathbf 1_{\rm aug}\frac{\|B_i(Z_i)-Y_i\|_F^2}{m}.
$$

Both terms share exactly one student forward. The optional term has coefficient 1 and the sum is not divided by two. At the first block identical reference inputs make this twice the ordinary loss when the two reference calls agree. The displayed nonfinite check enters the debugger. It does not restore a prior matrix or skip the failed slice automatically.

**Comparison** · **Partial match.** One target is the original block output. From the second block onward the ordinary term can include inherited error. The extra term explicitly compares outputs at the student’s input.

### 33. Backpropagate through the mask and take one AdamW step

**Main body**

§3.2, Eqs. (7)–(9), p. 6 write $A_e^*=A_e\odot GM_e$. The printed update has a plus sign,

$$
A_{e+1}=A_e+\eta\frac{\partial\mathcal L}{\partial A_e^*}\frac{\partial A_e^*}{\partial A_e}
=A_e+\eta\,GM_e\frac{\partial\mathcal L}{\partial A_e^*}.
$$

The derivative through Eq. (7) is entrywise. The final product in Eq. (9) denotes the action of this mask on the gradient. The main body discusses suppressing off-diagonal updates without specifying the optimizer’s moments.

**Released code**

[`quantize/affinequant.py` lines 217–219](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L217-L219) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
            optimizer = torch.optim.AdamW(
                [{"params":qlayer.let_parameters(use_shift),"lr":args.let_lr}, {"params":qlayer.lwc_parameters(),"lr":args.lwc_lr}],weight_decay=args.wd)
            loss_scaler = utils.NativeScalerWithGradNormCount()
```

[`quantize/affinequant.py` lines 275–278](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L275-L278) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
                    loss_list.append(loss.data)
                    optimizer.zero_grad()
                    norm = loss_scaler(loss, optimizer,parameters=qlayer.affine_parameters(use_shift))
                    norm_list.append(norm.data)
```

[`utils.py` lines 11–24](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/utils.py#L11-L24) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
def ampscaler_get_grad_norm(parameters, norm_type: float = 2.0) -> torch.Tensor:
    if isinstance(parameters, torch.Tensor):
        parameters = [parameters]
    parameters = [p for p in parameters if p.grad is not None]
    norm_type = float(norm_type)
    if len(parameters) == 0:
        return torch.tensor(0.)
    device = parameters[0].grad.device
    if norm_type == inf:
        total_norm = max(p.grad.detach().abs().max().to(device) for p in parameters)
    else:
        total_norm = torch.norm(torch.stack([torch.norm(p.grad.detach(),
                                                        norm_type).to(device) for p in parameters]), norm_type)
    return total_norm
```

[`utils.py` lines 26–46](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/utils.py#L26-L46) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
class NativeScalerWithGradNormCount:
    state_dict_key = "amp_scaler"

    def __init__(self):
        self._scaler = torch.cuda.amp.GradScaler()

    def __call__(self, loss, optimizer, clip_grad=None, parameters=None, create_graph=False, update_grad=True,retain_graph=False):
        self._scaler.scale(loss).backward(create_graph=create_graph, retain_graph=retain_graph)
        if update_grad:
            if clip_grad is not None:
                assert parameters is not None
                self._scaler.unscale_(optimizer)  # unscale the gradients of optimizer's assigned params in-place
                norm = torch.nn.utils.clip_grad_norm_(parameters, clip_grad)
            else:
                self._scaler.unscale_(optimizer)
                norm = ampscaler_get_grad_norm(parameters)
            self._scaler.step(optimizer)
            self._scaler.update()
        else:
            norm = None
        return norm
```

Zero gradients after constructing the loss. Scale the loss, backpropagate, unscale the optimizer’s gradients, measure the stacked global 2-norm on the selected parameters, call the scaler’s step, then update its scale. The call omits `clip_grad`, so the measured norm is diagnostic. Nonfinite gradients can suppress a step through GradScaler. The CUDA scaler constructor defaults in the inspected PyTorch 2.8.0 installation are an initial scale of 65536, growth by 2 after 2000 consecutive successful steps and backoff by 0.5 on overflow.

For every masked multiply the gradient on the raw matrix is $GM_e\odot\nabla_{A_e^*}\mathcal L$. Gradients from all consumers of a shared parameter accumulate. With default AdamW moments $(0.9,0.999)$ and zero decay, for each accepted update $j$ with gradient $g_j$, update the zero-initialized moments $m_j=0.9m_{j-1}+0.1g_j$ and $v_j=0.999v_{j-1}+0.001g_j^2$. Divide them by $1-0.9^j$ and $1-0.999^j$ respectively, then subtract $\eta\widehat m_j/(\sqrt{\widehat v_j}+10^{-8})$. Preserve optimizer and scaler state between minibatches and epochs within this block. The dependency declaration allows multiple PyTorch versions.

**Comparison** · **Same chain rule, different update.** The release minimizes by adaptive descent per minibatch. It does not implement the literal positive-gradient recurrence. Scaling a gradient by `sf` also affects its second moment, so it does not generally multiply the AdamW step by `sf`.

### 34. Select the permanent masks and discard temporary linears

**Main body**

§3.2, Eq. (6) and Fig. 2 end with a fully admitted band inside each allowed matrix. The main body gives no rules for restoring partial fits or rebuilding masks.

**Released code**

[`quantize/affinequant.py` lines 284–300](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L284-L300) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
            qlayer.clear_temp_variable()
            del optimizer

        if args.resume and i < len(affine_parameters):
            qkvmask_num = lm.model.config.hidden_size
            fc1mask_num = lm.model.config.hidden_size//lm.model.config.num_attention_heads
            values = torch.tensor([1 for i1 in range(qlayer.self_attn.q_proj.weight.data.size(1))]).cuda()
            maskqkv = torch.zeros(qlayer.self_attn.q_proj.weight.data.size(1), qlayer.self_attn.q_proj.weight.data.size(1)).cuda()
            for i1 in range(qkvmask_num):
                if i1 == 0:
                    mask1 = torch.diag(values[:len(values)-i1], i1)
                    mask2 = torch.diag(values[:len(values)-i1], -i1)
                else:
                    mask1 = torch.diag(args.sf*values[:len(values)-i1], i1)
                    mask2 = torch.diag(args.sf*values[:len(values)-i1], -i1)
                maskqkv = maskqkv + mask1 + mask2
            maskqkv = maskqkv - torch.eye(qlayer.self_attn.q_proj.weight.data.size(1)).cuda()
```

[`quantize/affinequant.py` lines 302–321](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L302-L321) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
            if "opt" in args.net.lower():
                maskfc = torch.zeros([qlayer.self_attn.out_proj.weight.data.size(0), qlayer.self_attn.out_proj.weight.data.size(1)]).cuda()
                head_size = qlayer.self_attn.out_proj.weight.data.size(0)//lm.model.config.num_attention_heads
            elif "llama" in args.net.lower():
                maskfc = torch.zeros([qlayer.self_attn.o_proj.weight.data.size(0), qlayer.self_attn.o_proj.weight.data.size(1)]).cuda()
                head_size = qlayer.self_attn.o_proj.weight.data.size(0)//lm.model.config.num_attention_heads
            
            values1 = torch.tensor([1 for i1 in range(head_size)]).cuda()
            ones = torch.zeros(head_size, head_size).cuda()
            for i1 in range(fc1mask_num):
                if i1 == 0:
                    mask1 = torch.diag(values1[:len(values1)-i1], i1)
                    mask2 = torch.diag(values1[:len(values1)-i1], -i1)
                else:
                    mask1 = torch.diag(args.sf*values1[:len(values1)-i1], i1)
                    mask2 = torch.diag(args.sf*values1[:len(values1)-i1], -i1)
                ones = ones + mask1 + mask2
            ones = ones - torch.eye(head_size).cuda()
            for i1 in range(lm.model.config.num_attention_heads):
                maskfc[i1*head_size:(i1+1)*head_size, i1*head_size:(i1+1)*head_size] = ones
```

[`models/int_llama_layer.py` lines 312–316](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L312-L316) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def clear_temp_variable(self):
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                del module.temp_weight
                del module.temp_bias
```

[`models/int_opt_layer.py` lines 390–394](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L390-L394) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def clear_temp_variable(self):
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                del module.temp_weight
                del module.temp_bias
```

[`quantize/affinequant.py` lines 324–326](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L324-L326) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        # real smooth and quantization
        qlayer.smooth_and_quant_inplace(lm.model.config.num_attention_heads, maskqkv, maskfc,use_matrix=use_matrix,use_ln_matrix=use_ln_matrix)
        if args.epochs>0:
```

After fresh fitting clear the linear temporary weights and biases and keep the last epoch’s masks. The final fold uses the parameters **after** the last optimizer step. On a resumed block rebuild the full $H$-wide mask and all $D$-wide per-head bands with the current `sf`, even when epochs are zero. A full-width resume mask can differ from the last floating-point offset calculation. An excluded corner that stayed exactly zero still contributes zero.

With positive epochs, restored blocks still compute their reference targets and advance the student stream. With zero epochs, the entire prefix intended for inference must already be available to reproduce a fitted model. On a cold zero-epoch start there is no first mask initialization. An incomplete loaded prefix can leave the previous masks in scope for an unfitted suffix.

**Comparison** · **Matches the intended end mask on resume.** A fresh fit uses the last constructed mask as-is. No optimizer or epoch state is reconstructed by the resume branch.

### 35. Write the norm and incoming projection parameters in place

**Main body**

§3.1, Eq. (4) sets the translated bias and transformed weight. §3.3, p. 7 describes merging into weights and biases and absorbing diagonal scales into normalization.

**Released code**

[`models/int_llama_layer.py` lines 318–327](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L318-L327) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    @torch.no_grad()
    def smooth_and_quant_inplace(self, num_heads, maskqkv=None, maskfc=None, use_matrix=False, use_ln_matrix=False):
        if self.let:
            for name, module in self.named_parameters():
                if "smooth_scale" in name:
                    module.data = truncate_number(module)
            smooth_ln_fcs_inplace(self.input_layernorm,[self.self_attn.q_proj, self.self_attn.k_proj, self.self_attn.v_proj],
                                    self.qkv_smooth_scale, maskqkv, self.qkv_smooth_shift, use_ln_matrix=use_ln_matrix)
            smooth_ln_fcs_inplace(self.post_attention_layernorm,[self.mlp.up_proj,self.mlp.gate_proj],
                                    self.fc1_smooth_scale, maskqkv, self.fc1_smooth_shift, use_ln_matrix=use_ln_matrix)
```

[`models/int_opt_layer.py` lines 396–406](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L396-L406) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    @torch.no_grad()
    def smooth_and_quant_inplace(self, num_heads, maskqkv=None, maskfc=None, use_matrix=False, use_ln_matrix=False):
        # return
        if self.let:
            for name, module in self.named_parameters():
                if "smooth_scale" in name:
                    module.data = truncate_number(module)
            smooth_ln_fcs_inplace(self.self_attn_layer_norm,[self.self_attn.q_proj, self.self_attn.k_proj, self.self_attn.v_proj],
                                    self.qkv_smooth_scale, maskqkv, self.qkv_smooth_shift, use_ln_matrix=use_ln_matrix)
            smooth_ln_fcs_inplace(self.final_layer_norm,[self.fc1],
                                    self.fc1_smooth_scale, maskqkv, self.fc1_smooth_shift, use_ln_matrix=use_ln_matrix)
```

[`models/transformation.py` lines 95–129](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/transformation.py#L95-L129) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
def smooth_ln_fcs_inplace(ln, fcs, scales,maskqkv,shifts, use_ln_matrix=False):
    ln.use_temporary_parameter = False
    if not isinstance(fcs, list):
        fcs = [fcs]


    if use_ln_matrix:
        if hasattr(ln, 'bias') and ln.bias is not None:
            ln.bias.sub_(shifts)
        else:
            del ln.bias
            ln.register_buffer('bias',-1*shifts)

        ln.c_inverse = (scales.mul(maskqkv)).inverse().contiguous()
    else:
        if hasattr(ln, 'bias') and ln.bias is not None:
            ln.bias.sub_(shifts)
            ln.bias.div_(scales)
        else:
            del ln.bias
            ln.register_buffer('bias',(-1*shifts)/scales)

        ln.weight.div_(scales)
    for fc in fcs:
        fc.use_temporary_parameter = False
        if hasattr(fc, 'bias') and fc.bias is not None:
            fc.bias.add_(fc.weight@shifts)
        else:
            del fc.bias
            fc.register_buffer('bias',fc.weight@shifts)

        if use_ln_matrix:
            fc.weight = fc.weight.matmul((scales.mul(maskqkv)).t())
        else:
            fc.weight.mul_(scales.view(1,-1))
```

Run with gradients disabled outside the training autocast scope. Threshold the updated raw scales once more. Disable temporary normalization. For a matrix subtract the shift from the old norm bias or register the negative shift as a new buffer. Store a contiguous inverse of the masked matrix. For a vector also divide the bias and the gain by the scale. For each incoming linear first add the untransformed weight times the shift to the bias or register that result if there was no bias. Then right-multiply by the transposed matrix or scale the input columns in place.

**Comparison** · **Matches the temporary affine equations.** Matrix-mode norms retain an explicit inverse buffer and multiply at inference. A biasless base model can now contain nonzero norm and projection biases.

### 36. Finish the permanent V/output and Q/K folds, then round the stored weights

**Main body**

§3.1, Eqs. (1), (2) and (4) place rounding after the basis change. §3.3 describes merging before inference. The main body gives no order for overwriting the paired projection parameters.

**Released code**

[`models/int_llama_layer.py` lines 328–335](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L328-L335) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
            smooth_fc_fc_inplace(self.self_attn.v_proj,self.self_attn.o_proj,
                                self.out_smooth_scale, num_heads, maskfc, self.out_smooth_shift)
            smooth_q_k_inplace(self.self_attn.q_proj, self.self_attn.k_proj,maskfc,
                                self.qkt_smooth_scale,use_matrix=use_matrix)
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                module.weight = module.weight_quantizer(module.weight)
                module.use_temporary_parameter=False
```

[`models/int_opt_layer.py` lines 407–414](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L407-L414) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
            smooth_fc_fc_inplace(self.self_attn.v_proj,self.self_attn.out_proj,
                                self.out_smooth_scale, num_heads, maskfc, self.out_smooth_shift)
            smooth_q_k_inplace(self.self_attn.q_proj, self.self_attn.k_proj, maskfc,
                                self.qkt_smooth_scale,use_matrix=use_matrix)
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                module.weight = module.weight_quantizer(module.weight)
                module.use_temporary_parameter=False
```

[`models/transformation.py` lines 132–161](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/transformation.py#L132-L161) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
def smooth_fc_fc_inplace(fc1, fc2, scales, num_heads, maskfc,shifts=None):
    # only support for v_proj and out_proh now.
    fc1.use_temporary_parameter = False
    fc2.use_temporary_parameter = False


    fc1.bias.sub_(shifts)
    fc1.bias = fc1.bias.matmul((scales.mul(maskfc)).inverse())
    fc1.weight = (scales.mul(maskfc)).inverse().t().matmul(fc1.weight)
    
    if hasattr(fc2, 'bias') and fc2.bias is not None:
        fc2.bias.add_(fc2.weight@shifts)
    else:
        del fc2.bias
        fc2.register_buffer('bias',fc2.weight@shifts)
    fc2.weight = fc2.weight.matmul((scales.mul(maskfc)).t())

def smooth_q_k_inplace(q_proj, k_proj, maskfc, scales, use_matrix=False):
    q_proj.use_temporary_parameter = False
    k_proj.use_temporary_parameter = False
    if not use_matrix:
        q_proj.weight.div_(scales.view(-1,1))
        q_proj.bias.div_(scales.view(-1))
        k_proj.weight.mul_(scales.view(-1,1))
        k_proj.bias.mul_(scales.view(-1))
    else:
        q_proj.weight = (scales.mul(maskfc)).inverse().t().matmul(q_proj.weight)
        q_proj.bias = q_proj.bias.matmul((scales.mul(maskfc)).inverse())
        k_proj.weight = scales.mul(maskfc).matmul(k_proj.weight)
        k_proj.bias = k_proj.bias.matmul(scales.mul(maskfc).t())
```

Use the V bias and weight resulting from the preceding step. Subtract the V/output shift before applying the inverse. Correct the output bias before changing the output weight. Then apply the Q/K reciprocal vector or paired matrices to the already compensated Q and K. Only now call each weight quantizer, which refits its grid on this final tensor with the final learned clipping logits. Replace the weight buffer with the decoded value and turn off temporary parameters. Biases are left floating.

**Comparison** · **Matches the intended order.** This is a new quantization of the final fold. Reusing the previous minibatch’s temporary tensor would use pre-update parameters and potentially different autocast arithmetic.

## Storage and inference

### 37. Advance the student prefix and register the fitted grids

**Main body**

§3.1, Eq. (4) indexes blocks and the text near Fig. 3 discusses effects of earlier blocks. The main body gives no prefix-buffer mutation order or grid serialization procedure. §3.3 describes half-precision inference.

**Released code**

[`quantize/affinequant.py` lines 324–339](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L324-L339) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        # real smooth and quantization
        qlayer.smooth_and_quant_inplace(lm.model.config.num_attention_heads, maskqkv, maskfc,use_matrix=use_matrix,use_ln_matrix=use_ln_matrix)
        if args.epochs>0:
            # update input of quantization model
            with torch.no_grad():
                with torch.cuda.amp.autocast():
                    for j in range(args.nsamples):
                        quant_inps[j] = qlayer(quant_inps[j].unsqueeze(0), attention_mask=attention_mask,position_ids=position_ids)[0]
            qlayer.register_scales_and_zeros()
            layers[i] = qlayer.to("cpu")
            affine_parameters[i] = qlayer.affine_state_dict()
            torch.save(affine_parameters, os.path.join(args.output_dir, "affine_parameters.pth"))
        else:
            qlayer.register_scales_and_zeros()
            qlayer.half()
            layers[i] = qlayer.to("cpu")
```

[`models/int_llama_layer.py` lines 368–371](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L368-L371) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def register_scales_and_zeros(self):
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                module.weight_quantizer.register_scales_and_zeros()
```

[`models/int_opt_layer.py` lines 451–454](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L451-L454) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def register_scales_and_zeros(self):
        for name, module in self.named_modules():
            if isinstance(module, QuantLinear):
                module.weight_quantizer.register_scales_and_zeros()
```

[`quantize/quantizer.py` lines 149–153](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/quantizer.py#L149-L153) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def register_scales_and_zeros(self):
        self.register_buffer('scales', self.scale)
        self.register_buffer('zeros', self.round_zero_point)
        del self.scale
        del self.round_zero_point
```

For positive epochs, take each current $Z_i$ sample through the permanently folded block under no-grad and CUDA autocast. Overwrite the same slot with $Z_{i+1}=\widehat B_i(Z_i)$. The reference stream already holds $X_{i+1}$. This forward precedes conversion of the whole model to FP16 and any optional packing.

Register the last **weight** step and rounded zero point as `scales` and `zeros` buffers, deleting the singular working attributes. The grid is $[m,1]$ for whole rows or $[m\lceil d/g\rceil,1]$ for grouped weights. Activation grid attributes are never registered this way. Install the wrapped block on CPU in place of the old decoder layer. For zero epochs just register, convert this layer to half and install it, without the prefix forward or a new fit checkpoint.

**Comparison** · **Code choice.** The next block trains against the floating reference stream with inputs from the final fake-quantized predecessor. Replaying a packed or already half-converted prefix is a different numerical path.

### 38. Checkpoint the fitted variables after each block

**Main body**

§3.1, Eq. (4) identifies the optimized basis and translation. The main body does not specify a checkpoint schema or a reconstruction path.

**Released code**

[`quantize/affinequant.py` lines 332–335](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L332-L335) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
            qlayer.register_scales_and_zeros()
            layers[i] = qlayer.to("cpu")
            affine_parameters[i] = qlayer.affine_state_dict()
            torch.save(affine_parameters, os.path.join(args.output_dir, "affine_parameters.pth"))
```

[`models/int_llama_layer.py` lines 360–366](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_llama_layer.py#L360-L366) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def affine_state_dict(self, destination=None, prefix='', keep_vars=False):
        if destination is None:
            destination = OrderedDict()
        for name, param in self.named_parameters():
            if name.find('smooth') > -1 or name.find('bound_factor') > -1:
                destination[prefix + name] = param if keep_vars else param.detach()
        return destination
```

[`models/int_opt_layer.py` lines 442–448](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/int_opt_layer.py#L442-L448) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def affine_state_dict(self, destination=None, prefix='', keep_vars=False):
        if destination is None:
            destination = OrderedDict()
        for name, param in self.named_parameters():
            if name.find('smooth') > -1 or name.find('bound_factor') > -1:
                destination[prefix + name] = param if keep_vars else param.detach()
        return destination
```

[`quantize/affinequant.py` lines 209–212](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L209-L212) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        if args.resume and i < len(affine_parameters):
            qlayer.load_state_dict(affine_parameters[i], strict=False)
        
        if args.epochs > 0 and not (args.resume and i < len(affine_parameters)):
```

For positive epoch counts, detach the named parameters that contain `smooth` or `bound_factor` into a CPU block dictionary. Save the dictionary of block dictionaries after each completed layer. It contains raw thresholded transform values, translations, the Q/K scale or matrix, and clipping logits. It omits the masks, optimizer state, folded projections, inverse buffers, activation statistics and token windows. This write occurs before the whole-model half conversion.

To reconstruct the release’s fitted blocks, start from the corresponding original base weights, rebuild the same parameter shapes and switches, load this dictionary as `--resume` and apply the mask-and-fold path. Even with zero epochs the driver still loads data and statistics and performs first-input capture. A change in the external mask coefficient can change the resulting weights without changing the loaded tensor values.

**Comparison** · **Code choice.** The fitted-variable checkpoint is sufficient only in combination with the original model, matching data dependencies and configuration. It is distinct from the folded model exported below.

### 39. Identify the optional packed-weight branch

**Main body**

§3.1, Eq. (1) specifies decoded arithmetic and §3.3 discusses inference. The main body does not specify an integer layout, packing kernel or interface.

**Released code**

[`main.py` line 319](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L319) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    parser.add_argument("--real_quant", default=False, action="store_true",)
```

[`quantize/affinequant.py` lines 18–19](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L18-L19) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
def get_named_linears(module):
    return {name: m for name, m in module.named_modules() if isinstance(m, QuantLinear)}
```

[`quantize/affinequant.py` lines 340–363](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L340-L363) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
        if args.real_quant:
            named_linears = get_named_linears(qlayer)
            for name, module in named_linears.items():
                scales = module.weight_quantizer.scales
                zeros = module.weight_quantizer.zeros
                group_size = module.weight_quantizer.group_size
                dim0 = module.weight.shape[0]
                scales = scales.view(dim0,-1)
                zeros = zeros.view(dim0,-1)
                q_linear = qlinear_cuda.QuantLinear(args.wbits, group_size, module.in_features,module.out_features,not module.bias is None)
                q_linear.pack(module.float().cpu(),  scales.float().cpu(), zeros.float().cpu())
                
                levels = name.split('.')
                if len(levels) > 1:
                    mod_ = qlayer
                    for l_idx in range(len(levels)-1):
                        if levels[l_idx].isdigit():
                            mod_ = mod_[int(levels[l_idx])]
                        else:
                            mod_ = getattr(mod_, levels[l_idx])
                    setattr(mod_, levels[-1], q_linear)
                else:
                    setattr(qlayer, name, q_linear)        
                del module        
```

None of the 76 scripts requests `--real_quant`. If separately enabled, this branch follows the student forward and checkpoint logic. Enumerate wrapped linears, reshape each saved scale and zero-point buffer to $[m,-1]$, construct an AutoGPTQ CUDA linear with the bit width, group size, dimensions and bias flag, then pack the decoded CPU float module with float CPU grids. Resolve the dotted module path and replace the linear. This replacement no longer runs the removed wrapper’s input quantizer.

**Comparison** · **Outside the scripted computation.** The imported AutoGPTQ package is external and its version is not pinned here. Its exact bit layout, kernel arithmetic and compatibility with activation quantization remain unverified.

### 40. Restore cache policy, convert to half and save the folded model

**Main body**

§3.3, p. 7 specifies half-precision inference after merging. §§3.3 and 4.3 discuss float, double and mixed transform precision. The main body gives no field-deletion or serialization procedure.

**Released code**

[`main.py` lines 367–374](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L367-L374) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    args.dtype = torch.float32

    # check
    if args.epochs > 0:
        assert args.lwc or args.let
        
    if (args.wbits<16 and args.wbits>=8) or (args.abits<16 and args.abits>=8):
        args.deactive_amp = True
```

[`quantize/affinequant.py` lines 77–82](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L77-L82) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    if args.deactive_amp and args.epochs>0:
        dtype = torch.float
        traincast = nullcontext
    else:
        dtype = args.dtype
        traincast = torch.cuda.amp.autocast
```

[`quantize/affinequant.py` lines 374–375](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L374-L375) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    model.config.use_cache = use_cache
    return model.half()
```

[`main.py` lines 480–495](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L480-L495) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    if args.save_dir:
        # delete affine parameters
        for name, module in lm.model.named_modules():
            if isinstance(module, QuantLinear):
                del module.weight_quantizer.lowbound_factor
                del module.weight_quantizer.upbound_factor
            if isinstance(module,QuantLlamaDecoderLayer) or isinstance(module,QuantOPTDecoderLayer):
                if args.let:
                    del module.qkv_smooth_scale
                    del module.qkv_smooth_shift
                    del module.out_smooth_scale
                    del module.out_smooth_shift
                    del module.fc1_smooth_scale
                    del module.fc1_smooth_shift           
        lm.model.save_pretrained(args.save_dir)  
        lm.tokenizer.save_pretrained(args.save_dir) 
```

The launched bit widths do not trigger the automatic AMP-disable condition. The base model starts in FP16. The driver requests float32 for capture and for the block being fitted, with CUDA autocast for the reference, minibatch and propagation calls. The permanent fold is outside that autocast scope. There is no script selection of the double or float-double alternatives. After all layers, restore the model’s saved cache flag and convert floating parameters and registered buffers to FP16. That includes the decoded weights, new biases, inverse matrices where present, and saved weight grids.

Every launch script supplies `--save_dir`. Before `save_pretrained`, remove both clipping logits from each remaining quantized linear and the QKV, output and MLP-input scale/shift pairs from each block. The deletion list leaves `qkt_smooth_scale` present, although its effect has already been folded. The tokenizer is saved separately.

**Comparison** · **Matches the final half conversion.** These scripts export floating decoded weights and custom block state. The quantizer bit width does not imply packed storage. The learned-variable file was produced earlier, before this cleanup.

### 41. Run the folded model through the original output head

**Main body**

§3.3 describes inference on the merged network. The main body does not specify loader behavior, runtime switches or the token-to-logit entry point.

**Released code**

[`main.py` line 507](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L507) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    evaluate(lm, args,logger)
```

[`main.py` lines 192–198](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L192-L198) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    else:
        if "opt" in args.net.lower():
            lm.model.model.decoder = lm.model.model.decoder.to(lm.device)
        elif "llama" in args.net.lower():
            lm.model = lm.model.to(lm.device)
        elif "falcon" in args.net.lower():
            lm.model.transformer = lm.model.transformer.to(lm.device)
```

[`main.py` lines 221–234](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L221-L234) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
            use_cache = lm.model.config.use_cache
            lm.model.config.use_cache = False
            lm.model.eval()
            nlls = []
            for i in tqdm(range(nsamples)):
                batch = testenc[:, (i * lm.seqlen) : ((i + 1) * lm.seqlen)].to(lm.device)
                if "opt" in args.net.lower():
                    outputs = lm.model.model.decoder(batch)
                elif "llama" in args.net.lower():
                    outputs = lm.model.model(batch)
                elif "falcon" in args.model:
                    outputs = lm.model.transformer(batch)
                hidden_states = outputs[0]
                logits = lm.model.lm_head(hidden_states)
```

[`main.py` line 251](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/main.py#L251) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
            lm.model.config.use_cache = use_cache
```

[`models/LMClass.py` lines 78–87](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/models/LMClass.py#L78-L87) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    def _model_call(self, inps):
        """
        inps: a torch tensor of shape [batch, sequence]
        the size of sequence may vary from call to call
        returns: a torch tensor of shape [batch, sequence, vocab] with the
        logits returned from the model
        """
        with torch.no_grad():

            return self.model(inps)["logits"]
```

[`quantize/affinequant.py` lines 65–73](https://github.com/bytedance/AffineQuant/blob/0f3ba9392bb0037f30750c4b2dbdd38469a2d7da/quantize/affinequant.py#L65-L73) · commit `0f3ba9392bb0037f30750c4b2dbdd38469a2d7da`

```python
    elif "falcon" in args.net.lower():
        layers = model.transformer.h
        model.transformer.word_embeddings.to(dev)
        model.transformer.ln_f.to(dev)
        model.lm_head.to(dev)
        DecoderLayer = QuantFalconDecoderLayer
        layer_name_prefix = "model.transformer.h"
    else:
        raise ValueError("Only support for opt/llama/Llama-2/falcon now")
```

The driver uses the in-memory model after saving. For the fixed-window forward, disable caching, take the original decoder’s output tensor at index zero, and apply the model’s existing language model head. The decoder still supplies the original embedding path, attention metadata and terminal normalization where configured. Its replaced blocks use the permanent weights, active input quantizers and any persistent inverses described above. The model-call wrapper can also request logits from the complete causal model. The fixed-window path restores its prior cache setting afterward.

**Verification boundary.** All quoted files opened at the stated commit. The launch paths were traced from source. The pinned checkout does not include the original calibration artifacts, a pinned AutoGPTQ implementation or a demonstrated stock-loader reconstruction of the custom modules. The local runtime had CPU PyTorch but lacked Transformers, AutoGPTQ and tqdm. The end-to-end CUDA fit, packing and saved-model reload were not executed. The rotary helper comes from the pinned Transformers dependency. The dependency source is absent from this checkout and the exact external helper file could not be opened. The rotation formula above explains the standard convention. Its implementation at that external version remains unverified. The cache and rotary operations above identify the library calls and their placement. Exact checkpoint-dependent tables and external kernels are outside the checkout. Falcon is named in the driver, but the tree contains no Falcon launch script and no corresponding scripted recipe is inferred.

**Comparison** · **Matches merged inference at the level of the paper’s block description.** Preserving W4A4 activation calls, any extra biases and matrix-mode inverse multiplications requires the wrapped forward or an equivalent implementation. The supplied run uses that forward directly. A generic reload of the base architecture is unverified.
