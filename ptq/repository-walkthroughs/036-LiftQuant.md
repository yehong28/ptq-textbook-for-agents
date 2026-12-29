# LiftQuant | Why does a two-bit proxy produce a 2.5-bit weight code?

**Liulu He, XuanAng Liu, Juntao Liu, Taolue Feng, Ting Lu, Chunsheng Gan, Zhiyv Peng, Yuan Du, Huanrui Yang, Yijiang Liu and Li Du.** *LiftQuant: Continuous Bit-Width LLM via Dimensional Lifting and Projection*, ICML 2026. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/he26z/he26z.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/he26z/he26z.pdf) · [Pinned source tree](https://github.com/Heliulu/LiftQuant/tree/72b3875c770e4579639931fed89dc95e4067edac)

LiftQuant represents a group of $d$ real weights with $D$ signs. For a normalized weight column $w$, a shared matrix $M\in\mathbb R^{d\times D}$ and code $y\in\{-1,+1\}^D$, the reconstruction is $My$. A layer-specific transform makes the weight distribution easier to encode. The driver fits this transform with a temporary uniform quantizer, replaces the proxy by binary codes and then corrects the block output.

**Execution path.** [README.md, L68–L94](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/README.md#L68-L94) selects Llama-2-7B, `--wbits 2`, `--expc 20to8`, 16-bit activations and KV, trainable transforms and weight correction. The checkout is `ptq/codebases/git-clones/Heliulu/LiftQuant/72b3875c770e4579639931fed89dc95e4067edac`. The README uses the earlier title “Arbitrary Bit-Width” for this project. [README.md, L3–L7](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/README.md#L3-L7)

**Entry-point blocker.** The literal command contains ambiguous option prefixes. Only the stage-specific names exist in the argument parser. [main.py, L136–L140](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/main.py#L136-L140) [main.py, L272–L278](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/main.py#L272-L278)

[README.md, L82–L85](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/README.md#L82-L85)

```bash
    --nsamples 4096 \
    --epochs 2 \
    --batch_size 2 \
    --calib_dataset redpajama \
```

[main.py, L155–L160](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/main.py#L155-L160)

```python
    parser.add_argument("--epochs1", type=int, default=10, help="Training epochs for bias and asymmetric scaling")
    parser.add_argument("--epochs2", type=int, default=10, help="Training epochs for bias and asymmetric scaling")
    parser.add_argument("--pre_epochs", type=int, default=0, help="Pre Training epochs for scaling and rotation_ov")
    # rename
    parser.add_argument("--nsamples1", type=int, default=128, help="Number of calibration data samples.")
    parser.add_argument("--nsamples2", type=int, default=128, help="Number of calibration data samples.")
```

The trace below interprets the recipe as `--nsamples1 4096 --nsamples2 4096 --epochs1 2 --epochs2 2`. This is an explicit reading assumption. Omitting those options would select 128 samples and ten epochs per stage. No command was run.

## 1. Establish the projection and its nominal bit rate

**Main body.** [§3.1, Eq. 1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/he26z/he26z.pdf#page=3) fits $M$ on standard Gaussian vectors by minimizing distance to a projected binary code. It describes orthonormal row initialization, temperature 10 and a search using auxiliary signs in the null space.

**Released code.** The README permits using a supplied matrix. The chosen path loads `lattice/20to8.pt` at conversion. [README.md, L57–L63](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/README.md#L57-L63) [quantize/tmplinear.py, L96–L109](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L96-L109) [quantize/tmplinear.py, L142–L148](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L142-L148) Here $D=20,d=8$, so the sign payload is $20/8=2.5$ bits per original scalar before padding, scales, transforms and uncompressed parameters. A projection with 4,096 input features uses 512 codes per row, or 1,280 packed bytes per row.

The separate generator defaults to **32-to-16**. It draws an unconstrained Gaussian matrix and optimizes it with Adam over five trials. The code shows no orthonormalization of that initial matrix. [lattice_generator2.py, L19–L25](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/lattice_generator2.py#L19-L25) [lattice_generator2.py, L86–L104](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/lattice_generator2.py#L86-L104)

[lattice_generator2.py, L91–L93](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/lattice_generator2.py#L91-L93)

```python
    M = torch.randn(D_out, D_in, requires_grad=True, device=device)
    optimizer = optim.Adam([M], lr=base_learning_rate)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=base_learning_rate/20)
```

It completes the matrix with right singular vectors, inverts the resulting square matrix, and takes signs of back-projected targets padded with all $2^{D-d}$ sign patterns. These discrete candidates are generated without gradients. Their reconstructions through $M$ remain differentiable. [lattice_generator2.py, L107–L136](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/lattice_generator2.py#L107-L136)

[lattice_generator2.py, L139–L144](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/lattice_generator2.py#L139-L144)

```python
        log_sum_exp_subset = torch.logsumexp(-temperature * dist_sq_matrix_subset, dim=1)
        softmin_values = -1.0 / temperature * log_sum_exp_subset
        total_loss = torch.mean(softmin_values) / D_out

        total_loss.backward()
        optimizer.step()
```

The smooth minimum is over **squared** distances. An approximate nearest-neighbor test selects the saved trial. The generator's defaults do not establish how the supplied 20-to-8 file was trained. [lattice_generator2.py, L30–L70](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/lattice_generator2.py#L30-L70) [lattice_generator2.py, L151–L165](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/lattice_generator2.py#L151-L165)

## 2. Collect the input statistics and original block targets

**Main body.** [§3.2, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/he26z/he26z.pdf#page=5) adapts non-Gaussian weights to the projection. [§4, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/he26z/he26z.pdf#page=6) specifies 4,096 RedPajama segments of 2,048 tokens.

**Released code.** The driver sizes the dataset by the larger stage count. On a cache miss it chooses random windows from sufficiently long documents. The cache filename includes family, dataset, count and length but omits the sampling seed. [main.py, L167–L174](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/main.py#L167-L174) [main.py, L295–L306](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/main.py#L295-L306) [main.py, L424–L454](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/main.py#L424-L454) [datautils.py, L13–L36](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/datautils.py#L13-L36)

The first-block catcher stores hidden states on CPU and retains one mask and position-embedding pair. The driver creates separate reference and working arrays. For Llama it folds normalization gains into Q/K/V and up/gate weight columns, replacing those gains by ones. [quantize/liftq.py, L99–L110](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L99-L110) [quantize/liftq.py, L141–L172](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L141-L172) [quantize/liftq.py, L189–L209](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L189-L209) [quantize/liftq.py, L218–L242](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L218-L242)

The current dense block runs on the reference stream before replacement. Hooks first collect token rows from eight examples for Q, output, up and down projections. The activation statistic used to initialize the first diagonal is the channel standard deviation divided by the overall standard deviation, clipped to $[1,16]$. Q/K/V share the initialization, as do up/gate. [quantize/liftq.py, L253–L281](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L253-L281) [quantize/utils.py, L39–L75](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/utils.py#L39-L75) [quantize/liftq.py, L297–L314](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L297-L314) [quantize/liftq.py, L361–L375](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L361-L375)

[quantize/liftq.py, L300–L307](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L300-L307)

```python
                        tmp = ((act_disturb['q_proj'].std(dim=0)/ act_disturb['q_proj'].std()).to(qlayer.self_attn.q_proj.a1.data))
                        tmp = torch.max(tmp, torch.tensor(1.).to(tmp))
                        tmp = torch.min(tmp, torch.tensor(16.).to(tmp))
                        expic = qlayer.self_attn.q_proj.expic
                        tmp = F.pad(tmp, (0, expic - tmp.shape[-1]), mode="constant", value=1.)
                        qlayer.self_attn.q_proj.a1.data = tmp
                        qlayer.self_attn.k_proj.a1.data = tmp
                        qlayer.self_attn.v_proj.a1.data = tmp
```

## 3. Fit the reversible transform with temporary rounding

**Main body.** [§3.2, Eqs. 2–3, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/he26z/he26z.pdf#page=5) writes $T=\operatorname{diag}(s_1)(P_1\otimes P_2)\operatorname{diag}(s_2)$. A uniform straight-through quantizer provides a tractable proxy while fitting $T$.

**Released code.** The temporary linear pads the input width to a multiple of 64, or 128 for widths above 10,000. It gives `a1` one entry per padded input and `a2` one per group of eight. The learned mixing factors each use orthogonal matrices around a trainable diagonal. Applying left and right matrix products to a reshaped row implements the Kronecker product. [quantize/liftq.py, L283–L297](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L283-L297) [quantize/tmplinear.py, L401–L443](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L401-L443) [trans_utils.py, L41–L73](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/trans_utils.py#L41-L73) [trans_utils.py, L323–L345](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/trans_utils.py#L323-L345) [trans_utils.py, L357–L397](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/trans_utils.py#L357-L397)

[quantize/tmplinear.py, L493–L501](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L493-L501)

```python
        self.weight = self.orilinear.weight.reshape(self.oc, self.transdim1, -1)  * self.clamp_ste(self.a1,0.02,50)
        #self.check_nan(self.weight,'transweight1')
        if self.input_trans:
            if self.training_trans:
                self.weight = self.Trans(self.weight)
            else:
                self.weight = Hadamard_trans(self.weight, self.transdim1, self.transdim2)
        #self.check_nan(self.weight,'transweight2')
        self.weight = self.weight * self.a2.repeat_interleave(self.root, dim=-1)
```

The temporary quantizer uses symmetric per-row extrema, a grid search minimizing the summed absolute error raised to 2.4 and midpoint `maxq / 2`. Thus two proxy bits give four levels with a half-integer zero point of 1.5. [gptq/quant.py, L34–L47](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/gptq/quant.py#L34-L47) [gptq/quant.py, L70–L127](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/gptq/quant.py#L70-L127) The scale multiplier $2\sigma(\alpha)$ starts at one. Straight-through rounding and clamping produce a temporary reconstruction. Dividing by the second diagonal, applying the inverse mixing and dividing by the first diagonal return it to original coordinates. [quantize/liftq.py, L388–L404](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L388-L404) [quantize/tmplinear.py, L446–L469](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L446-L469) [quantize/tmplinear.py, L506–L534](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L506-L534)

[quantize/tmplinear.py, L511–L517](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L511-L517)

```python
        self.weight = self.quantize(self.weight, self.quantizer.scale*2*F.sigmoid(self.quantizer.alpha), self.quantizer.zero, self.quantizer.maxq)
            

        self.weight = self.weight.reshape(self.oc, self.transdim1, -1)
        
        #self.weight = self.weight * (self.a3 / self.a2).repeat_interleave(self.root, dim=-1)
        self.weight = self.weight / (self.a2).repeat_interleave(self.root, dim=-1)
```

With the default `transmask='1110'`, AdamW includes the clipping parameter, transforms and both diagonals. The original weight list is omitted. The actual loss compares the outputs of the entire block, using mean squared error. When the stage uses the full sample count, the loop reserves the final 1/32, leaving 3,968 training examples under the stated interpretation. [main.py, L167–L174](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/main.py#L167-L174) [quantize/liftq.py, L405–L431](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L405-L431) [quantize/liftq.py, L438–L449](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L438-L449) [quantize/liftq.py, L470–L476](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L470-L476)

## 4. Replace each proxy by twenty signs per eight weights

**Main body.** [§3.3, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/he26z/he26z.pdf#page=5) standardizes transformed weights and finds binary codes. [§3.1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/he26z/he26z.pdf#page=3) proposes the accelerated search for this step.

**Released code.** The converter reconstructs the transformed original weight from the learned factors. It computes one RMS magnitude per output row and splits the normalized row into eight-dimensional vectors. [quantize/tmplinear.py, L111–L148](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L111-L148) The conversion passes through the parser's `fast_nearest` flag, which defaults to false. The README leaves it unset. [main.py, L167–L171](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/main.py#L167-L171) [quantize/tmplinear.py, L540–L551](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L540-L551)

[quantize/tmplinear.py, L154–L158](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L154-L158)

```python
            if self.fast_nearest:
                qnorm_weight = self.find_nearest_fast(norm_weight, T, self.root2-self.root, batch_size=128, device=device)
            else:
                codes = torch.empty((2**self.root2, self.root2), dtype=torch.float32, device=device)
                for i in range(self.root2):
```

[quantize/tmplinear.py, L164–L166](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L164-L166)

```python
                points = codes@T.t()
                indices = self.find_nearest_in_batches(norm_weight, points, batch_size=1024)    # (N,)
                qnorm_weight = codes[indices] 
```

The default constructs $2^{20}=1{,}048{,}576$ sign vectors and projects them. For a chunk of 1,024 targets, a full FP32 distance matrix alone would occupy 4 GiB. Distances use $\|a\|^2+\|p\|^2-2a^\top p$ followed by an argmin. The optional fast branch instead tries $2^{12}=4{,}096$ auxiliary patterns per target and returns the closest reconstruction among their signed candidates. [quantize/tmplinear.py, L159–L166](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L159-L166) [quantize/tmplinear.py, L198–L215](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L198-L215) [quantize/tmplinear.py, L217–L270](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L217-L270)

The selected signed values are multiplied by the row RMS. Conversion sets the binary maximum to one and resets the scale to twice the RMS. Consequently a reconstructed code $b\in\{0,1\}$ yields $(b-1/2)2\,\mathrm{RMS}$. The proxy's four levels are gone. [quantize/tmplinear.py, L168–L179](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L168-L179)

[quantize/tmplinear.py, L175–L180](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L175-L180)

```python
        del self.weight
        self.register_parameter('weight', nn.Parameter(qnorm_weight * l2 ))
        
        self.maxq = 1
        self.scale.data = l2*2. 
        M = torch.zeros(self.transdim2//self.root * self.root2, self.transdim2).to(T)
```

## 5. Fuse the projection and correct the block output

**Main body.** [§3.3, Eq. 4, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/he26z/he26z.pdf#page=5) combines the projection with inverse whitening. [Eq. 5, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/he26z/he26z.pdf#page=6) then refines the binary weights and decoding transform against the teacher output.

**Released code.** The transform's `to_buffer` method actually registers trainable inverse factors. The converter forms repeated diagonal blocks of $M^\top$ and left-multiplies the inverse right factor by this larger matrix. The block scale formerly shared by eight original coordinates expands to twenty lifted coordinates. [trans_utils.py, L399–L417](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/trans_utils.py#L399-L417) [quantize/tmplinear.py, L180–L193](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L180-L193)

[quantize/tmplinear.py, L189–L193](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L189-L193)

```python
        self.root = 1
        mr = self.Trans.linear_right.data.to(device)
        del self.Trans.linear_right 

        self.Trans.register_parameter('linear_right', nn.Parameter(M@mr))
```

The driver visits Q/K/V, attention output, a group for other architectures, gate/up and down before an `ALL` pass. The early passes convert matching modules with **zero correction epochs**. The final pass optimizes the converted modules together. [quantize/liftq.py, L496–L515](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L496-L515) [quantize/tmplinear.py, L540–L551](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L540-L551)

[quantize/liftq.py, L528–L535](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L528-L535)

```python
                if layer_group == ['ALL']:
                    epochs = args.epochs2
                    if args.nsamples2 == args.nsamples:
                        args.nsamples2 = args.nsamples2 - args.nsamples2//32
                    samplenums= args.nsamples2
                else:
                    epochs = 0
                    samplenums= 256
```

AdamW receives binary weight surrogates, row scales, inverse linear factors and both diagonal scalings. The model is first frozen, then matching parameters of converted modules are re-enabled. The code again uses block-output MSE. [quantize/liftq.py, L48–L58](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L48-L58) [quantize/liftq.py, L519–L525](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L519-L525) [quantize/liftq.py, L548–L566](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L548-L566) While training, the forward rounds a continuous surrogate shifted by 0.5, clips to zero or one and recenters. [quantize/tmplinear.py, L272–L277](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L272-L277) [quantize/tmplinear.py, L320–L342](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L320-L342)

With `--align 1`, the next block receives the reference output. The student still serves as the prediction inside each block, but its residual is removed at the boundary. The diagnostic difference computed immediately after this assignment compares copies of the reference in this mode. [quantize/liftq.py, L593–L618](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L593-L618)

[quantize/liftq.py, L601–L604](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L601-L604)

```python
                        if i < args.quant_start or args.align <= 1:
                            quant_inps[index:index+batch_size,] = fp_outs[index:index+batch_size,]*1.
                        else:
                            quant_inps[index:index+batch_size,] = qlayer(quant_inps[index:index+batch_size,].to(dtype).to(dev), attention_mask=attention_mask,position_embeddings=position_embeddings).to('cpu')
```

## 6. Separate packed storage from the two inference paths

**Main body.** [§3.3, Eq. 4, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/he26z/he26z.pdf#page=5) expresses the deployed multiply using the mapped activation, signed matrix and output scale.

**Released code.** The driver invokes packing before it advances to the next block. The packer normalizes by a clamped scale and rounds, then packs eight binary decisions per byte in least-significant-bit-first order. The signs agree with the training rule for positive scale away from exact ties. [quantize/liftq.py, L587–L591](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L587-L591) [quantize/tmplinear.py, L358–L382](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L358-L382)

[quantize/tmplinear.py, L375–L382](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L375-L382)

```python
        scale = self.clamp_ste(self.scale, minmin, maxmax)
        weight = torch.clamp(self.round_ste(self.weight/scale+self.maxq/2), 0, self.maxq)
        del self.weight
        weight = weight.reshape(-1,  8).to(torch.uint8)
        shifts = (1 << torch.arange(8, dtype=torch.uint8, device=weight.device))
        packed_weight = (weight * shifts).sum(dim=-1).to(torch.uint8)
        self.register_buffer('packed_weight', packed_weight)
        self.packed_flag = True
```

**Ordinary evaluation.** By default the driver saves one state dictionary. For reload it creates compatible packed modules before applying the dictionary with `strict=False`. Their forward unpacks the codes, reconstructs the ordinary weight through inverse transforms and calls floating-point linear multiplication. [main.py, L391–L418](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/main.py#L391-L418) [main.py, L458–L468](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/main.py#L458-L468) [quantize/tmplinear.py, L320–L342](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L320-L342)

[quantize/tmplinear.py, L384–L386](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L384-L386)

```python
    def forward(self, x):
        weight = checkpoint(self.get_weight, use_reentrant=False)
        return F.linear(x, weight[:, :self.ic].to(x), self.bias) 
```

**Accelerated chat.** The separate BitBLAS loader expects a prefix for non-layer and per-layer files, which the quantization driver emits only under `--save_per_layer`. It inverts the stored first diagonal and transposes the fused right matrix. [quantize/liftq.py, L116–L122](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L116-L122) [quantize/liftq.py, L624–L632](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/liftq.py#L624-L632) [chat/chat_bitblas_compile.py, L218–L238](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/chat/chat_bitblas_compile.py#L218-L238) [chat/chat_quant_bitblas.py, L395–L429](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/chat/chat_quant_bitblas.py#L395-L429)

[chat/chat_quant_bitblas.py, L246–L253](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/chat/chat_quant_bitblas.py#L246-L253)

```python
        a1 = self.a1.view(self.transdim1, self.transdim2).to(input_dtype)
        a2 = self.a2.view(self.transdim1, self.transdim3).to(input_dtype)
        
        x_mapped = (self.w1.to(input_dtype) @ ((x * a1) @ self.w2.to(input_dtype))) * a2

        x_mapped = x_mapped.view(Bsz, lens, -1)
        assert torch.isfinite(x_mapped).all(), "X_mapped contains NaN or Inf!"
        if Bsz * lens == 1 and self.kernel_id is not None:  
```

For one token with an available kernel the code dispatches a BitBLAS operation. Otherwise it unpacks signs and uses a floating linear call. The final multiplication by half the stored scale restores the signed amplitude. [chat/chat_quant_bitblas.py, L253–L259](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/chat/chat_quant_bitblas.py#L253-L259) [chat/chat_quant_bitblas.py, L297–L314](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/chat/chat_quant_bitblas.py#L297-L314) The single-file example and the named per-layer loader require different checkpoint layouts.

**Optional training.** [§4, p. 6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/he26z/he26z.pdf#page=6) describes a later cross-entropy pass on continuous parameters. The README separates this from block correction. Its end-to-end example passes `--expc n`, while the non-mixed loader passes that value into a constructor that expects two integers separated by `to`. The intended learnable list includes scales, both diagonals and the two inverse factors. [README.md, L99–L124](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/README.md#L99-L124) [e2efinetune.py, L267–L267](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/e2efinetune.py#L267-L267) [e2efinetune.py, L529–L542](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/e2efinetune.py#L529-L542) [e2e_utils.py, L110–L122](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/e2e_utils.py#L110-L122) [quantize/tmplinear.py, L401–L405](https://github.com/Heliulu/LiftQuant/blob/72b3875c770e4579639931fed89dc95e4067edac/quantize/tmplinear.py#L401-L405)

**Verification boundary.** This static trace distinguishes the README, the assumed stage counts and the optional paths. No downloaded code, model checkpoint or projection file was executed or deserialized. The payload and distance-memory figures are dimensional calculations. Measured memory, throughput, accuracy and checkpoint interoperability remain unverified.
