# Quamba2 | Which scales travel with a reordered state?

**Hung-Yueh Chiang, Chi-Chih Chang, Natalia Frumkin, Kai-Chiang Wu, Mohamed S. Abdelfattah and Diana Marculescu.** *Quamba2: A Robust and Scalable Post-training Quantization Framework for Selective State Space Models*, ICML 2025. [Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf) · [Archived text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf) · [Pinned source](https://github.com/enyac-group/Quamba/tree/c474646a922d176f0c6bca0d54cf0fcda8cf9c65)

Quamba2 makes three decisions at different times. A first pass chooses which channels can share a scale. A second pass measures their ranges in the reordered model. During generation a third set of scales controls the recurrent state carried between tokens. Confusing these statistics changes both the clusters and the errors that survive across time.

**Source boundary.** The checkout is `ptq/codebases/git-clones/enyac-group/Quamba/c474646a922d176f0c6bca0d54cf0fcda8cf9c65` at commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`. This chapter follows the Mamba2-8B W4A8 conversion, the grouped state space duality (SSD) kernels and the supplied W4AX configuration. The same revision contains a distinct Mamba1 selective scan. Its calibration path differs from the grouped path traced here.

## 1. Start on a fresh conversion

**Main body.** Figure 5 ([p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=5)) maps the precisions within a Mamba2 block. Section 4.2 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=6)) extends quantization to the embedding and language head. The README converts the NVIDIA checkpoint first ([README.md, L173–L194](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/README.md#L173-L194)) and selects a grouped W4A8 run on LAMBADA.

[README.md, L207–L215](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/README.md#L207-L215) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```bash
--quantize \
--group_heads \
--apply_gptq \
--quantize_embedding \
--quantize_lm_head \
--w_bits 4 \
--a_bits 8
--pretrained_dir ./pretrained_models \
--log_dir logs
```

There is a shell line break after `--a_bits 8` without a continuation character. As printed, the Python process receives the precision flags and the shell treats `--pretrained_dir` as the start of a separate command. The trace of saving assumes that the two lines are joined. Otherwise the default directory is `None` and the conversion can run without the requested export ([utils.py, L64–L81](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/utils.py#L64-L81), [quamba/modelutils_mamba.py, L853–L872](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L853-L872)).

The driver infers `mamba2` from the basename, loads an FP16 model and the 8B SentencePiece tokenizer and enters conversion ([main.py, L14–L29](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/main.py#L14-L29), [utils.py, L18–L46](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/utils.py#L18-L46)). If the generated checkpoint directory already exists, the conversion helper loads it immediately. Its ordinary path name encodes W/A widths and model name, so changing grouping, GPTQ or calibration flags can reuse a previous result ([quamba/modelutils_mamba.py, L763–L795](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L763-L795)).

[quamba/modelutils_mamba.py, L799–L806](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L799-L806) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
    model = configure_model(model, model_type, use_had_transform=True) # W4A16 needs had_transform as well
    logging.info(f"Target bit-width W{args.w_bits}A{args.a_bits}")
    if args.a_bits == 8:
        # Run calibration to get scale and reorder params
        if args.group_heads:
            logging.info(f"Reordering weights and activations for head grouping")
            reorder_params = get_reorder_params(model, model_type, tokenizer, num_samples=512, seq_len=512)
            reorder_mamba(model, reorder_params)
```

The preparation step rotates the embedding, folds the last normalization weights into a cloned head and replaces mixers with observable `Mamba2Simple` modules after fusing block norms into the input projections ([quamba/modelutils_mamba.py, L82–L104](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L82-L104)). The grouped branch then reorders before calibrating. The ungrouped branch calls a different observer pipeline, and A16 skips both activation calibration and reordering ([quamba/modelutils_mamba.py, L808–L826](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L808-L826)).

## 2. Recover the statistic and the two cluster assignments

**Main body.** Section 4.1 ([p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=5)) describes sorting by channel maximum, clustering heads, then clustering channels within each group of heads. The implementation distinguishes two reductions.

[quamba/reorder_utils.py, L24–L29](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/reorder_utils.py#L24-L29) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
        hidden_dim = inputs.shape[-1]
        inputs = inputs.view(-1, hidden_dim)
        coming_scales = torch.mean(inputs.abs(), dim=0).float().cpu()

        if name in act_scales:
            act_scales[name] = torch.max(act_scales[name], coming_scales)
```

The first pass averages absolute values over all tokens of each example and keeps the **maximum of those means**. An isolated extreme token can therefore rank below a persistently large channel. The hook of interest is `mixer.x_conv_out` after convolution ([quamba/reorder_utils.py, L138–L154](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/reorder_utils.py#L138-L154), [quamba/qMamba2.py, L225–L233](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMamba2.py#L225-L233)). Reordering uses a fixed 512 examples truncated to 512 tokens, independent of the later calibration arguments. The code opens the Pile validation file and calls `shuffle(seed=42)` without retaining its return value, then indexes the original dataset ([quamba/reorder_utils.py, L43–L50](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/reorder_utils.py#L43-L50)).

[quamba/reorder_utils.py, L86–L90](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/reorder_utils.py#L86-L90) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
def group_wise_sort_indices(tensor, headdim, ssd_ngroups, nhead_groups=4, ndim_groups=4):
    device = tensor.device
    reshaped_tensor = tensor.view(ssd_ngroups, -1, headdim)     # calibrated channel max: (ssd_ngroups*nheads*headdim), per-channel statistics
    _, nheads, _ = reshaped_tensor.shape                        # Reshape the per-channel statistics to (ssd_ngroups, nheads, headdim)
    dim_indices = torch.argsort(reshaped_tensor, dim=-1)        # channel-wised sort for each head : [sort([0, 1, 2, ..., hdim-1]), sort([0, 1, 2, ..., hdim-1]), ...]
```

The helper works within each existing SSD group. It sorts channels within each head, L2-normalizes each sorted profile and applies Ward agglomerative clustering to the head profiles. The head labels reorder both the head index and the flattened channel index ([quamba/reorder_utils.py, L91–L112](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/reorder_utils.py#L91-L112)).

[quamba/reorder_utils.py, L116–L122](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/reorder_utils.py#L116-L122) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
        for row_start, row_end in head_group_ranges:
            head_scales = sorted_dim_tensor_np[g][row_start:row_end, :]
            head_scales_t = head_scales.transpose()
            init_center = head_scales_t[0::headdim//ndim_groups, :]
            # initize KMeans with centers to avoid reordering the channels
            dim_clustering = KMeans(n_clusters=ndim_groups, init=init_center).fit(head_scales_t)
            assert np.all(np.diff(dim_clustering.labels_) >= 0), "dim clustering label should be monotonic increasing"
```

A consequential detail is the source of `head_scales`. The slice boundaries come from counts of **sorted** head labels. The array `sorted_dim_tensor_np` contains channel-sorted profiles in their **original head order**. When heads from one cluster were interleaved with others, the K-means fit can use a different set of profiles from the heads that later receive its boundaries. The routine also requires monotone channel labels. It returns measured group sizes, and the local constant `[48, 12, 2, 2]` is bypassed when `dim_groups` is appended ([quamba/reorder_utils.py, L123–L134](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/reorder_utils.py#L123-L134), [quamba/reorder_utils.py, L153–L165](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/reorder_utils.py#L153-L165)).

## 3. Carry the permutation through the block

**Main body.** Equation (3) ([p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=4)) and Section 4.2 ([p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=5)) motivate preserving channel order through the recurrence. In a PyTorch linear weight, the output axis is dimension zero. The permutation therefore acts on rows of the input projection and columns of the output projection ([quamba/reorder_utils.py, L57–L66](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/reorder_utils.py#L57-L66)).

[quamba/reorder_utils.py, L180–L184](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/reorder_utils.py#L180-L184) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
        in_proj_output_index = torch.arange(layers[i].mixer.in_proj.out_features)
        in_proj_output_index[0:layers[i].mixer.d_ssm] = ch_idx # reorder z
        in_proj_output_index[layers[i].mixer.d_ssm:2*layers[i].mixer.d_ssm] = ch_idx + layers[i].mixer.d_ssm # reorder x
        in_proj_output_index[-layers[i].mixer.nheads:] = head_idx + 2*layers[i].mixer.d_ssm + 2*layers[i].mixer.ngroups*layers[i].mixer.d_state # reorder dt
        reorder_linear(layers[i].mixer.in_proj, out_reorder_index=in_proj_output_index)
```

The gate and x slices share the feature permutation. The final time-step slice follows the head permutation. The B and C slices keep their original SSD groups. Only the x channels of the depthwise convolution change order, and its bias follows its weights ([quamba/reorder_utils.py, L76–L82](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/reorder_utils.py#L76-L82), [quamba/reorder_utils.py, L186–L188](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/reorder_utils.py#L186-L188)).

[quamba/reorder_utils.py, L190–L195](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/reorder_utils.py#L190-L195) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
        layers[i].mixer.A_log.data = layers[i].mixer.A_log[head_idx].data
        layers[i].mixer.D.data = layers[i].mixer.D[head_idx].data
        layers[i].mixer.dt_bias.data = layers[i].mixer.dt_bias[head_idx].data
        # NOTE(brian1009): reorder the gated_rms_norm, out_proj, to match the reordered channels
        reorder_norm(layers[i].mixer.norm, reorder_index=ch_idx)
        reorder_linear(layers[i].mixer.out_proj, in_reorder_index=ch_idx)
```

The head permutation also moves the transition, skip and time-bias parameters. Gated normalization and the output projection consume the feature permutation. This is why no token-wise sort appears in decoding.

## 4. Count the scales after sorting

The next pass observes reordered inputs and outputs. It opens the same Pile file by default, truncates each document to the configured maximum, allocates a fresh inference cache per example and runs with zero sequence offset ([quamba/modelutils_mamba.py, L330–L370](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L330-L370)). The reference mixer exposes the final state after copying it into that cache ([quamba/qMamba2.py, L249–L261](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMamba2.py#L249-L261)). This samples end-of-prompt states. It does not recursively feed quantized states through the calibration examples.

[quamba/modelutils_mamba.py, L290–L298](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L290-L298) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
                elif is_BC(op):
                    observers[i][op + ":input"] = PerSSDGroupObserver(
                        n_bits=a_bits,
                        clip_ratio=a_clip_ratio,
                        sym=True,
                        dstate=mixer.d_state,
                    )
                elif is_ssm_state(op):
                    observers[i][op + ":input"] = CachedStatesCrossHeadMinmaxObserver(
```

The three specialized input observers are selected by module name. Other inputs and outputs use a per-tensor observer ([quamba/modelutils_mamba.py, L271–L320](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L271-L320)). Their reductions implement different notions of a group.

| Tensor | Range measurement | Number of scales for eight SSD groups, four head clusters, four channel clusters and state size 128 |
| --- | --- | --- |
| x | One absolute maximum per head/channel cluster inside each SSD group ([quamba/observer.py, L202–L229](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/observer.py#L202-L229)) | 128 |
| B and C | One absolute maximum across tokens and state coordinates per SSD group, separately for each matrix ([quamba/observer.py, L131–L154](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/observer.py#L131-L154)) | 8 each |
| Cached state | Maximum over examples, heads and channels within a cluster, retaining the state coordinate ([quamba/observer.py, L323–L337](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/observer.py#L323-L337)) | 16,384 |

The paper's `m × n` counts the x scales within one SSD group in this layout. The implementation packs cluster sizes into cumulative boundaries ([quamba/qMamba2.py, L42–L64](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMamba2.py#L42-L64)) and checks the scale shapes in the grouped scan ([quamba/triton/quant_ssd_combined.py, L90–L108](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/triton/quant_ssd_combined.py#L90-L108), [quamba/triton/quant_ssd_combined.py, L125–L127](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/triton/quant_ssd_combined.py#L125-L127)). The symmetric observer divides by the positive integer limit and applies a minimum scale ([quamba/observer.py, L16–L31](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/observer.py#L16-L31)).

## 5. Separate projection packing from the scan

**Main body.** Section 4.2 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=6)) places weight quantization after Hadamard fusion and folds output scaling into the projection. Section 6.1 ([p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=8)) distinguishes that projection recipe from the treatment of x, B and C inside the SSM.

[quamba/modelutils_mamba.py, L830–L833](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L830-L833) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
    model = fuse_had_matrices(model) 
    # Apply GPTQ to quantize linear
    if args.apply_gptq:
        model = apply_gptq(model, tokenizer, device, w_bits=args.w_bits)
```

The Hadamard wrapper previously transformed a cloned weight for each call. Fusion applies the transforms to the stored weight and sets a flag that prevents repetition ([quamba/qLinearLayer.py, L860–L877](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qLinearLayer.py#L860-L877), [quamba/modelutils_mamba.py, L375–L386](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L375-L386)). GPTQ then draws a separate 128 WikiText2 samples of length 1,024. In each block it observes the input and output projections together, quantizes in groups of 128 with dampening 0.01 and replays the completed block. The language head has a separate pass ([quamba/modelutils_mamba.py, L389–L402](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L389-L402), [quamba/modelutils_mamba.py, L438–L473](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L438-L473), [quamba/modelutils_mamba.py, L478–L506](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L478-L506)). Within a group each rounded column changes the remaining weights. The module receives reconstructed weights and a table of group scales ([quamba/gptq_utils.py, L147–L184](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/gptq_utils.py#L147-L184)).

[quamba/qMamba2.py, L854–L863](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMamba2.py#L854-L863) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
        qmixer.in_proj = W4A8B8O8LinearParallel.from_fp16(
            originalLayer=copy.deepcopy(originalLayer.in_proj),
            input_scale=act_scales["in_proj:input"],
            output_scales=[
                act_scales["z_act:input"],          # z scale
                act_scales["x_conv_in:input"],      # x scale
                act_scales["B_conv_in:input"],      # B scale
                act_scales["C_conv_in:input"],      # C scale
                act_scales["dt_act:input"],         # dt scale
            ],
```

The converted input projection has five output ranges for z, x, B, C and the time step. The converter repeats each output scale across its slice, associates GPTQ group scales with a per-output-channel scale and packs the codes ([quamba/qLinearLayer.py, L454–L502](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qLinearLayer.py#L454-L502), [quamba/marlin_utils.py, L239–L253](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/marlin_utils.py#L239-L253)). The division below moves inverse output scaling into the channel factor. The input scale stays a separate GEMM argument.

[quamba/marlin_utils.py, L255–L256](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/marlin_utils.py#L255-L256) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
    if out_scales is not None:
        s_channel = s_channel / out_scales.to(s_channel.device).to(dtype=torch.float)
```

The packing helper permutes codes and scales for the kernel and packs eight four-bit codes per 32-bit word ([quamba/marlin_utils.py, L49–L70](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/marlin_utils.py#L49-L70), [quamba/marlin_utils.py, L266–L279](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/marlin_utils.py#L266-L279)). The input projection emits INT8 and the output projection emits half precision ([quamba/qLinearLayer.py, L515–L529](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qLinearLayer.py#L515-L529), [quamba/qLinearLayer.py, L228–L246](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qLinearLayer.py#L228-L246)). The embedding has its own row-wise format. Its scale uses the row maximum divided by eight without taking absolute values first. It adds an offset of eight, clips to 0–15, interleaves and packs ([quamba/qEmbedding.py, L26–L51](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qEmbedding.py#L26-L51)). The W4A8 language head follows a quantized final norm ([quamba/modelutils_mamba.py, L615–L641](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L615-L641), [quamba/modelutils_mamba.py, L647–L657](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L647-L657)).

## 6. Compare filling the cache with consuming it

The grouped convolution and scan share the x cluster boundaries and the post-convolution B and C scales ([quamba/qMamba2.py, L869–L901](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMamba2.py#L869-L901)). The scan stores quantized log-transition and skip parameters with FP32 scales, plus an FP16 time bias ([quamba/qChunkScan.py, L105–L139](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qChunkScan.py#L105-L139)). Both grouped entry points bind these parameters ([quamba/qChunkScan.py, L157–L188](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qChunkScan.py#L157-L188)).

[quamba/qMamba2.py, L971–L975](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMamba2.py#L971-L975) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
        x, B, C = self.conv1d.forward(xBC.transpose(1, 2))
        x = rearrange(x, "b (h p) l -> b l h p", p=self.headdim)
        B = rearrange(B, "b (g n) l -> b l g n", g=self.ngroups)
        C = rearrange(C, "b (g n) l -> b l g n", g=self.ngroups)
        y = self.qchunk_scan(x, dt, B, C, z=None, return_final_states=ssm_state is not None)
```

During prefill the combined implementation computes time-step cumulative sums, chunk states, state passage between chunks, a C/B product and a within-chunk scan. It requests FP32 chunk states and uses FP16 matrix arithmetic in parts of that computation ([quamba/triton/quant_ssd_combined.py, L146–L161](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/triton/quant_ssd_combined.py#L146-L161)). The INT8 operand checks therefore describe stored inputs, with wider intermediates.

[quamba/triton/quant_ssd_combined.py, L162–L164](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/triton/quant_ssd_combined.py#L162-L164) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
    final_states = _quamba2_quant_ssm_states(final_states, x_head_group_range, x_dim_group_range, ssm_state_scale)
    if cu_seqlens is None:
        return out, final_states
```

The last state goes into an INT8 cache, as does convolution history ([quamba/qMamba2.py, L977–L982](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMamba2.py#L977-L982), [quamba/qMamba2.py, L1023–L1036](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMamba2.py#L1023-L1036)). With positive sequence offset the mixer takes a one-token update path ([quamba/qMamba2.py, L938–L944](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMamba2.py#L938-L944), [quamba/qMamba2.py, L997–L1019](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMamba2.py#L997-L1019)). Triton looks up the head and channel cluster by comparing indices with the cumulative boundaries. It restores x and the previous state with distinct scales, then reconstructs the transition, time increment, B, C and D ([quamba/triton/selective_state_update.py, L304–L345](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/triton/selective_state_update.py#L304-L345)).

[quamba/triton/selective_state_update.py, L353–L359](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/triton/selective_state_update.py#L353-L359) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
    state = state * dA + dB * x[:, None]
    # !!!!!!!!!!!!!! This is important !!!!!!!!!!!!!! Triton division seems to be not numerical stable
    qstates = tl.clamp(tl.extra.cuda.libdevice.rint((state*1e6) / (state_scale_load*1e6)), -128, 127) # Triton 3.0.0 required
    tl.store(state_ptrs, qstates, mask=(offs_m[:, None] < dim) & (offs_n[None, :] < dstate))
    out = tl.sum(state * C[None, :], axis=1)
    if HAS_D:
        out += x * D
```

The current readout uses the updated floating-point state. Rounding and saturation affect the **next** token through memory. The mixer gates and normalizes the output and applies a live Hadamard transform with the reciprocal output-projection input scale ([quamba/qMamba2.py, L904–L918](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMamba2.py#L904-L918), [quamba/qMamba2.py, L984–L994](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qMamba2.py#L984-L994), [quamba/qHadamard.py, L30–L35](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/qHadamard.py#L30-L35)). Offline weight fusion leaves this activation transform in place.

## 7. Distinguish selecting a mixed model from searching for one

**Main body.** Sections 4.2 and 5.4 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=6), [p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=7), [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=8)) describe performance sensitivity and evolutionary search. The mixed example supplies a completed configuration ([README.md, L236–L248](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/README.md#L236-L248), [quamba/modelutils_mamba.py, L836–L844](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L836-L844)).

[quamba/modelutils_mamba.py, L703–L707](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L703-L707) · commit `c474646a922d176f0c6bca0d54cf0fcda8cf9c65`

```python
                if layer_wise_hybrid_config:
                    #Case 1: bitwidth of each layer is specified, each layers only create the block/norm with the specified bitwidth
                    bit_config = layer_wise_hybrid_config[i]
                    (quantize_norm_fn, quantize_mixer_fn) = quant_function_pairs[bit_config]
                    mixers[bit_config] = quantize_mixer_fn(
```

Counting the [released per-layer choices](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/configs/hybrid/mamba2-8b/hybrid_blocks_config.json#L1-L1) gives 14 W4A16 blocks among 56, at zero-based indices `0, 4, 5, 9, 10, 17, 21, 22, 28, 33, 35, 48, 49, 54`. The remaining 42 use W4A8. The supplied configuration selects a mixer and norm directly. Without it the builder constructs both modes and selects the first available one ([quamba/modelutils_mamba.py, L715–L743](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L715-L743)). This route demonstrates how the selected model runs. It does not recover the candidate scores or rerun the evolutionary search.

The exporter saves class names for the ordinary model or per-layer class dictionaries for hybrid blocks ([quamba/modelutils_mamba.py, L853–L901](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/modelutils_mamba.py#L853-L901)). The quantized loader builds modules from the configuration and restores a state dictionary ([quamba/quamba_mixer_seq.py, L78–L110](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/quamba_mixer_seq.py#L78-L110), [quamba/quamba_mixer_seq.py, L424–L449](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/quamba/quamba_mixer_seq.py#L424-L449)). The example requests just one zero-shot task through the evaluation harness ([main.py, L41–L50](https://github.com/enyac-group/Quamba/blob/c474646a922d176f0c6bca0d54cf0fcda8cf9c65/main.py#L41-L50)). The six-task averages over five runs in Section 5.1 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/chiang25a/chiang25a.pdf#page=6)) require separate evidence.

**Verification limits.** Source links and excerpts were checked against the pinned tree. Scale counts and the configuration tally are arithmetic checks. The third-party Mamba, CUTLASS, transform, Megatron and evaluation submodule directories in this checkout are empty. No downloaded code, model conversion, CUDA or Triton kernel, checkpoint reload or benchmark was run.
