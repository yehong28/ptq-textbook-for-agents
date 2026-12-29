# AQLM · How an eight-weight group becomes one index

Vage Egiazarian, Andrei Panferov, Denis Kuznedelev, Elias Frantar, Artem Babenko and Dan Alistarh. [Extreme Compression of Large Language Models via Additive Quantization](https://proceedings.mlr.press/v235/egiazarian24a.html), ICML 2024. The main references below use the [conference PDF](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf). A [later revision](https://arxiv.org/pdf/2401.06118v4#page=6) changes one consequential assignment.

AQLM chooses a small collection of vectors that can replace consecutive groups of weights. For a projection $W$ with $m$ output rows and $d$ input columns, and $N$ calibration token vectors in the columns of $X$, the criterion is $\|(W-\hat W)X\|_F^2$. An approximation with a larger weight error can win if its errors cancel on the observed inputs. Once all projections are compressed, a second objective asks the entire transformer block to reproduce its own output on the same inputs.

**Selected path.** [Vahe1994/AQLM at `e79a896ed6656fe4ed06193d42d004e7d0bbdbb2`](https://github.com/Vahe1994/AQLM/tree/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2), checkout `ptq/codebases/AQLM`. The following steps instantiate the README placeholders with the documented Llama 2 7B model, a local file containing 1,024 tokenized RedPajama windows and an initially empty save directory. One CUDA device is visible. The trace distinguishes the model that `main.py` uses immediately from a separately converted model using the inference library. Statements about execution follow source inspection.

## 1. Resolve the number of choices per group

**Main body.** [§3.1, Eqs. (1)–(3), p. 4](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=4) assigns one index per codebook to each contiguous group of $g$ entries in a row. With $M$ books and $B$ bits per index there are $M$ lookups, each into $2^B$ possible vectors. Their sum supplies the group before scaling. [Figure 3, p. 6](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=6) applies one scale to each output row.

**Released code.** The launch command fixes the shape of both the optimization and the saved codes.

[README.md L224–239](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/README.md#L224-L239)

```bash
python main.py $MODEL_PATH $DATASET_PATH \
 --nsamples=1024 \
 --val_size=128 \
 --num_codebooks=1 \
 --nbits_per_codebook=16 \
 --in_group_size=8 \
 --relative_mse_tolerance=0.01 \
 --finetune_batch_size=32 \
 --finetune_max_epochs=10 \
 --finetune_early_stop=3 \
 --finetune_keep_best \
 --local_batch_size=1 \
 --offload_activations \
 --wandb \
 --resume \
 --save $SAVE_PATH
```

The [model example](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/README.md#L201-L209) and [README.md L242–251](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/README.md#L242-L251) give the choices for the two placeholders. [main.py L664–710](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L664-L710) supplies the remaining format defaults. [src/aq.py L52–66](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L52-L66) checks divisibility, validates the capacity of the integer dtype and sets `codebook_size = 2**nbits_per_codebook`.

**Comparison.** Here $M=1$, $B=16$, $g=8$, and each group spans one output. A single 16-bit choice addresses 65,536 eight-vectors. The word *additive* still describes the general method, although there is only one summand here. The index budget is two bits per weight. The table, scales and training dtype must be counted separately.

## 2. Form the train and validation sequences

**Main body.** [§4.1, p. 7](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=7) uses a RedPajama subset with 4,096 positions. Algorithm 1 takes a single data argument. The sampling and holdout convention matter because they change $X$.

**Released code.** [main.py L839–858](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L839-L858) resolves devices. [main.py L881–892](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L881-L892) loads the model and enters calibration if neither a full load nor the skip flag was requested. [src/modelutils.py L48–83](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/modelutils.py#L48-L83) takes the configured weight dtype on the automatic path and requires a locally available model. The 4,096-token window and seed zero come from [main.py L609–614](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L609-L614) and [main.py L647–653](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L647-L653). [src/datautils.py L16–19](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/datautils.py#L16-L19) and [src/datautils.py L210–225](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/datautils.py#L210-L225) seed the random generators, then slice the pretokenized input file before making the split.

[main.py L50–59](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L50-L59)

```python
    if args.val_size > 0:
        all_ids = torch.randperm(len(data))
        train_ids, val_ids = all_ids[args.val_size :], all_ids[: args.val_size]
        train_data = [data[i] for i in train_ids]
        val_data = [data[i] for i in val_ids]
    else:
        train_data = data
        val_data = None

    results = quantize_aq(model, train_data, val_data, args)
```

**Comparison.** With the specified file, the first 128 positions in a random permutation go to validation. The remaining 896 sequences supply 3,670,016 training tokens. Each validation target is held out from both the projection fits and the block gradients. A fresh draw from the repository's online corpus loader would define a different calibration set.

## 3. Capture the input to the first decoder block

**Main body.** [Algorithm 1, lines 1–4, p. 6](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=6) starts with embedded tokens, retrieves the first block and defines its output as a target.

**Released code.** [main.py L81–118](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L81-L118) checks sequence lengths, locates the embedding device and allocates per-device buffers. The temporary module below receives the hidden state at the first block boundary.

[main.py L128–133](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L128-L133)

```python
        def forward(self, inp, **kwargs):
            inps[cache["i"] // nsamples_per_device][cache["i"] % nsamples_per_device] = inp
            cache["i"] += 1
            for forward_arg_name in forward_arg_names:
                cache[forward_arg_name] = kwargs.get(forward_arg_name)
            raise CatcherExit()
```

[main.py L135–161](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L135-L161) passes an all-ones attention mask, catches the deliberate interruption and restores the original block. [main.py L165–181](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L165-L181) repeats the capture for validation, allocates a second buffer for each split and disables the KV cache for subsequent block replays.

**Comparison.** The saved hidden states are the actual block inputs. Only one mask and position-ID pair survives the training capture, from its final call. Validation metadata is discarded. Reusing that pair assumes compatible positions and masks across the fixed-length inputs. A padded or packed dataset with example-dependent positions would require a separate check.

## 4. Fix the block targets before replacing any linear

**Main body.** Algorithm 1 lines 4–7 and [§3.4, pp. 5–6](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=6) distinguish $Y_{\rm block}$ from the individual projection inputs $X$. Only the block loss needs the former.

**Released code.** [src/modelutils.py L140–156](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/modelutils.py#L140-L156) identifies decoder blocks and their linear modules. The absent `--true-sequential` switch selects one group for the entire block.

[main.py L202–205](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L202-L205)

```python
        if args.true_sequential:
            sequential = get_sequential_groups(model)
        else:
            sequential = [list(find_sublayers(layer).keys())]
```

[main.py L207–242](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L207-L242) first checks for an existing numbered block because the launcher sets `--resume`. A saved block bypasses fitting. For a fresh block the code computes validation targets and constructs training engines. The Mixtral gate exclusion is inactive on Llama. [main.py L446–473](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L446-L473) temporarily wraps each selected linear, copies each original block output into the training target buffer and removes the wrappers.

[main.py L481–483](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L481-L483)

```python
    def forward(self, input, *args, **kwargs):
        self.aq_handler.add_batch(input)
        return self.wrapped_layer(input, *args, **kwargs)
```

**Comparison.** All projections see inputs from one unchanged version of the current block. The dense output projection in attention therefore receives dense upstream attention outputs during statistics collection. Earlier blocks have already been compressed. This target differs from the hidden state of a separate dense network replayed from the embedding layer.

## 5. Reduce each projection's inputs to their second moments

**Main body.** [§3.2, Eqs. (4)–(7), pp. 4–5](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=5) replaces dot products of projected tokens with a weighted inner product of weights. Off-diagonal entries of $XX^\top$ couple errors in different input groups.

**Released code.** [aq_engine.py L19–28](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/aq_engine.py#L19-L28) allocates a separate square float64 buffer for each projection. `add_batch` flattens batch and sequence, counts the token rows, then transposes.

[aq_engine.py L34–42](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/aq_engine.py#L34-L42)

```python
        if len(inp.shape) == 3:
            inp = inp.reshape((-1, inp.shape[-1]))
        tmp = inp.shape[0]
        inp = inp.t()

        self.XTX *= self.nsamples / (self.nsamples + tmp)
        self.nsamples += tmp
        inp = math.sqrt(1 / self.nsamples) * inp.to(self.XTX.dtype)
        self.XTX += inp.matmul(inp.t())
```

**Comparison.** With $n$ previous tokens and $t$ new columns $Z$, the update is $H'=(nH+ZZ^\top)/(n+t)$. Thus `XTX` equals $XX^\top/N$ under the paper's column convention. No mean is subtracted. A sequence twice as long would have twice as much weight. The division changes the loss scale and preserves the minimizers for fixed data.

## 6. Initialize scales before clustering

**Main body.** Algorithm 1 line 8, [§3.3, p. 5](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=5) and Figure 3 initialize the per-unit scale with $\|W_i\|_2$ and reconstruct a row by scaling the concatenated vectors.

**Released code.** [aq_engine.py L49–62](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/aq_engine.py#L49-L62) creates the quantized weight from a detached float32 copy for initialization. [src/aq.py L37–52](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L37-L52) gives the stabilizer and integer dtype. [src/aq.py L76–81](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L76-L81) reshapes the matrix to $[m,d/8,1,8]$.

[src/aq.py L83–86](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L83-L86)

```python
            if scale_nbits > 0:
                scales = weight_groupwise.norm(dim=(2, 3), keepdim=True) + self.EPS
            else:
                scales = weight_groupwise.flatten(1, -1).norm(dim=-1).view(-1, 1, 1, 1) + self.EPS
```

[src/aq.py L89–108](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L89-L108) registers learnable scales, divides every tile by its scale, restores the matrix axes and sends the normalized weights to clustering.

**Comparison.** The default `scale_nbits=0` selects one unquantized scale per row. The scale is $\|W_i\|_2+10^{-9}$, so a zero row can be divided safely in the initialization dtype. The normalized groups of large and small rows compete in the same codebook. The initial row norm is trainable afterward.

## 7. Fit the codebook and assign the first indices

**Main body.** [§3.1, p. 4](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=4) initializes one dictionary at a time, subtracting the selected representatives before fitting the next dictionary.

**Released code.** [main.py L714–730](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L714-L730) supplies a 100-iteration cap and no centroid subsample. [src/aq.py L292–317](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L292-L317) defaults to the Torch implementation and forms $md/8$ normalized eight-vectors. [src/kmeans.py L24–33](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/kmeans.py#L24-L33) and [src/kmeans.py L48–80](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/kmeans.py#L48-L80) initialize with a random permutation, assign each point $x$ by maximizing $x^\top c-\|c\|^2/2$, then replace occupied centroids by their assigned means on the single device. This score gives the same ranking as minimum squared Euclidean distance. The convergence check at [src/kmeans.py L101–117](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/kmeans.py#L101-L117) runs every ten iterations starting at zero. An early break leaves the preceding, already close centroids in place.

[src/aq.py L339–352](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L339-L352)

```python
            codebook_i, _, _ = fit_kmeans(
                weight_residue if chosen_ids is None else weight_residue[chosen_ids, :],
                k=codebook_size,
                max_iter=max_iter,
                devices=devices,
                **kwargs,
            )
            codes_i, reconstructed_weight_i = find_nearest_cluster(weight_residue, codebook_i, devices=devices)

        codes_i = codes_i.reshape(num_out_groups, num_in_groups, 1)
        codebook_i = codebook_i.reshape(1, codebook_size, out_group_size, in_group_size)
        weight_residue -= reconstructed_weight_i
        codes.append(codes_i)
        codebooks.append(codebook_i)
```

**Comparison.** The final assignment covers every tile. The residual subtraction is real, but no second book consumes the residual in this recipe. [src/aq.py L110–116](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L110-L116) creates trainable float32 vectors of shape $[1,65536,1,8]$ and frozen int32 indices of shape $[m,d/8,1]$. At this point the indices reflect normalized weight distances. Activation statistics first influence them through the following optimization.

## 8. Decode the current indices and compute one full-batch loss

**Main body.** [§3.3, Eq. (8), p. 5](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=5) uses the stored second moment to avoid materializing token predictions at every update.

**Released code.** [src/aq.py L144–145](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L144-L145), [src/aq.py L180–183](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L180-L183) and [src/aq.py L200–210](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L200-L210) supply the unrounded table and row scales to the decoder. Each book receives an offset equal to its position times its cardinality. The integer index therefore implements a one-hot choice even though no one-hot tensor is stored.

[src/utils.py L79–91](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/utils.py#L79-L91)

```python
    codebook_offsets = torch.arange(
        0, num_codebooks * codebook_size, codebook_size, device=codes.device
    )  # shape: [num_codebooks]
    reconstructed_weight_flat = F.embedding_bag(
        codes.flatten(0, -2) + codebook_offsets, codebooks.flatten(0, 1).flatten(-2, -1), mode="sum"
    )  # [prod(dims) * num_out_groups * num_in_groups, out_group_size * in_group_size]

    reconstructed_weight_groupwise = reconstructed_weight_flat.view(
        list(codes.shape[:-3]) + [num_out_groups, num_in_groups, out_group_size, in_group_size]
    )
    if scales is not None:
        reconstructed_weight_groupwise = reconstructed_weight_groupwise.mul(scales)
    return reconstructed_weight_groupwise.swapaxes(-3, -2).reshape(list(codes.shape[:-3]) + [out_features, in_features])
```

The signs of both error factors reverse together relative to Eq. (8).

[aq_engine.py L130–131](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/aq_engine.py#L130-L131)

```python
        delta_weight = (quantized_weight - reference_weight).to(self.XTX.dtype)
        return (delta_weight @ self.XTX).flatten() @ delta_weight.flatten() / self.quantized_weight.out_features
```

**Comparison.** For $D=\hat W-W$, the scalar is $\langle DH,D\rangle_F/m=\|DX\|_F^2/(Nm)$. The row scale participates in this loss. Squaring the raw centroid residual from k-means would drop the activation cross terms. [aq_engine.py L108–129](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/aq_engine.py#L108-L129) shows how the reference is cast to the decoded weight dtype before subtraction. The subsequent conversion to float64 cannot recover information lost in that subtraction.

## 9. Fit continuous parameters before the first discrete update

**Main body.** The section headings put beam search first, but [Algorithm 1 lines 9–11](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=6) put the Adam update first. §3.3 specifies 100 full-batch Adam steps at $10^{-4}$ per round.

**Released code.** The optimizer receives the trainable parameters of the quantized weight, including the scale. The integer indices have no gradient.

[aq_engine.py L64–67](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/aq_engine.py#L64-L67)

```python
        differentiable_parameters = nn.ParameterDict(
            {name: param for name, param in self.quantized_weight.named_parameters() if param.requires_grad}
        )
        opt = torch.optim.Adam(differentiable_parameters.values(), lr=args.lr, betas=(0.0, 0.95), amsgrad=True)
```

[main.py L731–760](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L731-L760) sets the learning rate, 100 steps per round, beam width one and a cap of 1,000 rounds. [aq_engine.py L74–105](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/aq_engine.py#L74-L105) computes the loss, checks finite values, applies the stopping rule, then calls `zero_grad`, `backward` and `step` in that order. After the continuous steps the solver draws a seed and enters discrete search.

[aq_engine.py L85–88](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/aq_engine.py#L85-L88)

```python
                if step == 0 and args.relative_mse_tolerance is not None:
                    if loss.item() / previous_best_loss > (1.0 - args.relative_mse_tolerance):
                        return self.quantized_weight  # early stopping; no updates after last epoch's beam search
                    previous_best_loss = min(previous_best_loss, loss.item())
```

**Comparison.** The implementation follows the algorithm's order. At step zero the denominator is the best loss at the start of any prior round. For a positive finite denominator, a ratio strictly above 0.99 returns the weights left by the previous search. Equality allows another round. No rollback to the best earlier codes occurs. This condition measures the combined effect of both updates.

## 10. Score a candidate in the context of the whole output row

**Main body.** [§3.2, Eqs. (5)–(7), p. 5](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=5) allows the search to score one changed code by updating only the terms it affects.

**Released code.** [aq_engine.py L180–188](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/aq_engine.py#L180-L188) casts the reference and statistics to book precision. [src/aq.py L237–254](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L237-L254) chooses the activation loss because `XTX` is present. [src/beam_search_xtx.py L63–110](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/beam_search_xtx.py#L63-L110) decodes the current solution, computes a separate loss for each row and shuffles input groups and then the books within each group. For a group $G$, let $p$ be its old scaled vector. The solver removes that contribution from the decoded row when forming the residual.

[src/beam_search_xtx.py L215–221](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/beam_search_xtx.py#L215-L221)

```python
    cand_weights = codebooks[codebook_index]  # [codebook_size, out_group_size, in_group_size], all replacement codes

    delta_weight_without_part = reference_weight - beam_weights
    delta_weight_without_part[:, :, input_group_slice] += prev_weight_part

    # dWTXTX is equivalent to < X @ (W - \sum BiCi except current codebook), X @ SOMETHING >
    dWTXTXg = delta_weight_without_part @ XTX[..., input_group_slice]  # [beam_size, out_features, in_group_size]
```

Let $R=W-\hat W+\operatorname{pad}_G(p)$, written here for one row. [src/beam_search_xtx.py L195–213](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/beam_search_xtx.py#L195-L213) recovers $p$ using the row scale. [src/beam_search_xtx.py L224–267](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/beam_search_xtx.py#L224-L267) computes the new and old quadratic terms and a linear term for the difference between candidate $c$ and $p$. Both vectors include their scale.

[src/beam_search_xtx.py L269–272](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/beam_search_xtx.py#L269-L272)

```python
        # finally, combine them to get MSE
        candidate_squared_errors = (
            beam_losses[beam_id, None, :] - 2 * dot_products + XnewBkC_norms_sq - XoldBkC_norms_sq
        )  # shape: [codebook_size, num_out_groups]
```

**Comparison.** The score change is
$$
-2(RH_{:,G})(c-p)^\top + cH_{G,G}c^\top-pH_{G,G}p^\top .
$$
The quadratic terms use the diagonal submatrix, while the first product uses **all** input rows of $H_{:,G}$. Replacing that product with one confined to $G$ would make earlier choices elsewhere in the row invisible. Although the objective agrees with Eq. (7), the float32 search and float64 loss contraction need not rank close alternatives identically.

## 11. Commit the surviving hypothesis

**Main body.** §3.2 keeps the best $k$ candidates per output unit across the beam. Algorithm 1 line 11 returns the updated configuration to the next round.

**Released code.** [src/beam_search_xtx.py L278–284](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/beam_search_xtx.py#L278-L284) first retains the smallest losses within each parent. This next selection compares the parents together.

[src/beam_search_xtx.py L321–326](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/beam_search_xtx.py#L321-L326)

```python
    flat_best = best_losses.flatten(0, 1).topk(dim=0, k=beam_size, largest=False)
    best_hypo_source_ids = flat_best.indices // k_best
    arange_out_groups = torch.arange(num_out_groups, device=device)
    best_hypo_codes = best_indices.flatten(0, 1)[flat_best.indices, arange_out_groups].reshape(
        beam_size, num_out_groups
    )
```

[src/beam_search_xtx.py L338–345](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/beam_search_xtx.py#L338-L345) copies the winning parent for each output group, changes the current index and reconstructs its row before continuing. [src/beam_search_xtx.py L112–142](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/beam_search_xtx.py#L112-L142) returns the first hypothesis. [src/aq.py L240–254](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L240-L254) writes the selected codes back to the quantized weight.

**Comparison.** Width one examines all 65,536 choices for this coordinate but carries only one row configuration to the next coordinate. There is no guarantee of a joint optimum. The existing choice is among the candidates, so in exact arithmetic each coordinate can only improve or preserve the loss. Ties have no explicit preference for the old index.

## 12. Replace the linears and fit the block jointly

**Main body.** [§3.4 and Algorithm 1 lines 14–20, p. 6](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=6) freeze the indices and minimize output error through the entire block. The paper includes codebooks, scales, normalization parameters and any biases.

**Released code.** [main.py L256–283](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L256-L283) installs a `QuantizedLinear` with the original bias wherever it finds the old module by identity. [src/aq.py L18–34](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/aq.py#L18-L34) decodes the weight for `F.linear`. After the whole group is installed, [main.py L294–307](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L294-L307) converts the block to float32, permits TF32 during fitting and restores the original block dtype afterward.

[src/finetune.py L67–78](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/finetune.py#L67-L78)

```python
    differentiable_parameters_by_name = {name: param for name, param in layer.named_parameters() if param.requires_grad}
    param_names, differentiable_parameters = zip(*differentiable_parameters_by_name.items())
    differentiable_parameters = nn.ParameterList(differentiable_parameters)
    for param in differentiable_parameters:
        param.grad = torch.zeros_like(param)
    if replicas:
        replacement_tables = _make_parameter_replacement_tables(layer, replicas, param_names, differentiable_parameters)

    print(f"Fine-tuning {sum(param.numel() for param in differentiable_parameters)} parameters")
    opt = torch.optim.Adam(
        differentiable_parameters, lr=args.finetune_lr, betas=(args.finetune_adam_beta1, args.finetune_adam_beta2)
    )
```

The new Adam uses $10^{-5}$ and $(0.9,0.95)$ from [main.py L773–796](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L773-L796). [src/finetune.py L249–270](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/finetune.py#L249-L270) casts each input and target to float32 and reduces the squared output errors with `F.mse_loss`. [src/finetune.py L80–108](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/finetune.py#L80-L108) and [src/finetune.py L136–167](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/finetune.py#L136-L167) accumulate 32 single-sequence gradients, each divided by 32, producing 28 optimizer steps per full training epoch. [src/utils.py L124–138](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/utils.py#L124-L138) draws the permutation outside the repetition loop, so each iterator reuses its order.

**Comparison.** The optimizer includes every parameter still marked trainable in the block. Discrete codes remain frozen. Unlike the scalar loss in step 8, the gradients now pass through attention, residual additions and the MLP, so errors in different projections can compensate for each other.

## 13. Choose the block and pass its output forward

**Main body.** Algorithm 1 line 17 describes a tolerance on improvement. Line 21 differs between the [ICML proceedings, p. 6](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf#page=6) and [arXiv v4, p. 6](https://arxiv.org/pdf/2401.06118#page=3). The proceedings assign the fitted output back to $Y_{\rm block}$. The later version assigns it to $X_{\rm block}$.

**Released code.** [src/finetune.py L110–134](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/finetune.py#L110-L134) measures validation loss before the first update and saves the initial trainable parameters. Epochs are capped at ten by the command in step 1.

[src/finetune.py L196–208](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/finetune.py#L196-L208)

```python
        if run_validation:
            if valid_loss_epoch < best_loss:
                print(f"new best loss {valid_loss_epoch:.2e} on epoch {epoch}")
                best_loss = valid_loss_epoch
                best_parameters_by_name = deepcopy(differentiable_parameters_by_name)
                worse_count = 0
            else:
                worse_count += 1
                if worse_count >= args.finetune_early_stop:
                    break

    if run_validation:
        layer.load_state_dict(best_parameters_by_name, strict=False)
```

[main.py L310–338](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L310-L338) saves the fitted block and refreshes both output buffers. [main.py L538–551](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L538-L551) writes the fitted predictions into those buffers after any diagnostic loss calculation.

[main.py L340–346](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L340-L346)

```python
        layers[layer_index] = layer.to(layer_device_original)
        del layer
        torch.cuda.empty_cache()

        inps, outs = outs, inps
        if run_validation:
            val_inps, val_outs = val_outs, val_inps
```

**Comparison.** Validation uses strict improvement and three consecutive failures, independently of the 1% projection threshold. Restoration follows from validation being active. The swap then gives the next block the new hidden states, exactly the assignment in v4. The proceedings line alone leaves the next input unspecified. A replay using the pre-fit targets would change every later calibration problem.

## 14. Separate the native checkpoint from the exported representation

**Main body.** Figure 3 describes the logical tensors. [§4.2, p. 8](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=8) additionally distinguishes an end-to-end KL fine-tune. It is outside this command.

**Released code.** [main.py L310–315](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L310-L315) and [main.py L357–367](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L357-L367) save numbered block objects, arguments and parameters outside the blocks. [src/modelutils.py L251–276](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/modelutils.py#L251-L276) restores the blocks and loads the remaining state. During the launcher's own inference pass, [main.py L372–408](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/main.py#L372-L408) replays successive blocks with caching disabled, then [src/modelutils.py L117–123](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/src/modelutils.py#L117-L123) applies final normalization and the vocabulary projection. The linears still use the differentiable decoder from step 12. The separate top-level [finetune.py L937–972](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/finetune.py#L937-L972) implements teacher-to-student KL, distinct from `src/finetune.py` inside calibration.

The optional [README.md L378–385](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/README.md#L378-L385) conversion uses [convert_to_hf.py L50–77](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/convert_to_hf.py#L50-L77) to rename projection parameters, cast floating values to half precision and pack integer indices. It leaves the vocabulary head outside the compressed set.

[convert_to_hf.py L29–31](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/convert_to_hf.py#L29-L31)

```python
def pack_int_data(data: torch.IntTensor, nbits: int) -> torch.IntTensor:
    data[data >= 2 ** (nbits - 1)] -= 2**nbits
    return data.to(get_int_dtype(nbits))
```

[convert_to_hf.py L16–25](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/convert_to_hf.py#L16-L25) selects int16 here. [convert_to_hf.py L80–100](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/convert_to_hf.py#L80-L100) writes the format metadata into the configuration. [convert_to_hf.py L161–175](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/convert_to_hf.py#L161-L175) writes the state and config before the optional safetensors reload.

**Comparison.** A native int32 index of 65,535 becomes signed int16 $-1$. It still names the last row of the book. [inference_lib/src/aqlm/utils.py L30–31](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/utils.py#L30-L31) recovers the unsigned value by reduction modulo $2^{16}$. A direct signed lookup would misinterpret the stored representation. For a single $4096\times4096$ projection, exported indices occupy 4 MiB, the FP16 table 1 MiB and scales 8 KiB. Those tensors alone cost $2.50390625$ bits per weight. The native int32 code array alone consumes 8 MiB.

## 15. Select the CUDA forward path after conversion

**Main body.** [§4.4, p. 9](https://proceedings.mlr.press/v235/egiazarian24a/egiazarian24a.pdf#page=9) describes GPU matrix-vector inference for a 16-bit book. The main text leaves batch dispatch and the location of scaling open.

**Released code.** [inference_lib/src/aqlm/inference.py L29–61](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference.py#L29-L61) allocates codebooks, packed indices, scales and any bias. [inference_lib/src/aqlm/inference.py L68–93](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference.py#L68-L93) prepares two operators and chooses one on each call.

[inference_lib/src/aqlm/inference.py L95–96](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference.py#L95-L96)

```python
        threshold = 256 if input.device.type == "xpu" else 6
        self.use_gemv_rule = lambda input: math.prod(input.shape[:-1]) <= threshold
```

[inference_lib/src/aqlm/inference_kernels/kernel_selector.py L21–46](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/kernel_selector.py#L21-L46) matches this CUDA shape. With at most six input vectors, [inference_lib/src/aqlm/inference_kernels/cuda_kernel.cpp L148–181](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/cuda_kernel.cpp#L148-L181) iterates over flattened vectors. [inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu L38–50](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu#L38-L50) interprets the stored bits as unsigned indices and looks up the vectors. On the FP16 branch, [inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu L69–94](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu#L69-L94) performs paired multiply-adds, combines partials in float and writes the reduced value in half precision.

With seven or more input vectors, [inference_lib/src/aqlm/inference_kernels/cuda_kernel.cpp L256–275](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/cuda_kernel.cpp#L256-L275) allocates an entire dense matrix. [inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu L112–138](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu#L112-L138) expands the unsigned lookups into it and [inference_lib/src/aqlm/inference_kernels/cuda_kernel.cpp L294–301](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/cuda_kernel.cpp#L294-L301) calls `F::linear`. Both paths share the same final operation.

[inference_lib/src/aqlm/inference_kernels/cuda_kernel.cpp L101–104](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/cuda_kernel.cpp#L101-L104)

```cpp
  flat_output *= scales.flatten().unsqueeze(0);
  if (bias.has_value()) {
    flat_output += bias->unsqueeze(0);
  }
```

**Comparison.** Since the scale is constant within each output row, scaling its dot product is algebraically equivalent to scaling each decoded group before multiplication. Rounding can differ. A batch of seven one-token sequences crosses the same boundary as a single seven-token prompt. For the projection in step 14 the dense temporary in the latter path alone requires 32 MiB at FP16.

## Appendix evidence and remaining limits

[Appendix C, pp. 13–14](https://raw.githubusercontent.com/mlresearch/v235/main/assets/egiazarian24a/egiazarian24a.pdf#page=13) specifies 8M Llama 2 calibration tokens and Adam at $10^{-4}$ with $(0.90,0.95)$ for both continuous stages. This launcher provides 4,194,304 tokens including validation. Its projection optimizer has a zero first beta and AMSGrad enabled, while its block optimizer uses $10^{-5}$. These settings identify different recipes even with identical codebook dimensions.

The comparison covers the conference method, the corrected assignment in arXiv v4, one local calibration path and its optional CUDA conversion. The dataset bytes, actual weights, external loader, compiled kernels and model outputs were not verified by running them. The storage figures count specified tensors, excluding allocator overhead and the rest of the model.
