# FlatQuant | What stays online after the weights absorb the inverse

**Yuxuan Sun, Ruikang Liu et al.** *FlatQuant: Flatness Matters for LLM Quantization*, ICML 2025. [Paper](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf) · [Archived text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf) · [Pinned source](https://github.com/ruikangliu/FlatQuant/tree/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1)

A linear layer can operate on transformed features if its weights undo the change of coordinates. FlatQuant exploits the fact that rounding breaks this equivalence. It learns coordinates that reduce the output error of a whole Transformer block after quantization. The weight correction can happen once, while the input transformation must still happen for every token.

**Source boundary.** The checkout is `ptq/codebases/FlatQuant` at commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`. The trace follows LLaMA-3-8B W4A4KV4 from calibration to simulated evaluation, then follows the separate packing and inference example. Those paths differ in how they handle the cache and in which operations they fuse.

## 1. Resolve the Q, K and V precisions separately

**Main body.** Section 4.1 ([p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=5), [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=6)) specifies 128 WikiText-2 samples of 2,048 tokens, batch size four, 15 epochs, symmetric per-channel weights and per-token activations. It evaluates both round-to-nearest (RTN) and GPTQ.

[scripts/llama-3/llama-3-8b/w4a4kv4.sh, L3–L10](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/scripts/llama-3/llama-3-8b/w4a4kv4.sh#L3-L10) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```bash
python ./main.py \
    --model ./modelzoo/meta-llama/Meta-Llama-3-8B \
    --w_bits 4 --a_bits 4 \
    --k_bits 4 --k_asym --k_groupsize 128 --v_bits 4 --v_asym --v_groupsize 128 \
    --cali_bsz 4 --epoch 15 --flat_lr 5e-3 \
    --lwc --lac --cali_trans --add_diag \
    --output_dir ./outputs --save_matrix \
    --lm_eval --lm_eval_batch_size 16
```

The script matches the example at [README.md, L97–L111](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/README.md#L97-L111). The path contains lowercase `llama` in `meta-llama`, selecting the eager LLaMA implementation with a sequence length of 2,048 ([flatquant/model_utils.py, L76–L84](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_utils.py#L76-L84), [flatquant/model_utils.py, L15–L26](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_utils.py#L15-L26)). The loader samples contiguous random windows in the concatenated training text ([flatquant/data_utils.py, L17–L30](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/data_utils.py#L17-L30)). The command abbreviates `--epochs` as `--epoch`, an unambiguous prefix under the parser's defaults. It sets the base learning rate to 0.005 and keeps the default dataset and sample count ([flatquant/args_utils.py, L64–L97](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/args_utils.py#L64-L97)).

The four-bit activation flag controls the inputs to linear projections. The additional query quantizer **after** the query projection stays at 16 bits. Keys and values use four-bit asymmetric quantization. The weight quantizer defaults to symmetric RTN ([flatquant/args_utils.py, L38–L55](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/args_utils.py#L38-L55), [flatquant/args_utils.py, L101–L120](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/args_utils.py#L101-L120)). The entry point wraps each block's attention and MLP, calibrates the wrappers, saves the matrices, then modifies the weights ([main.py, L21–L39](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/main.py#L21-L39), [flatquant/model_tools/llama_utils.py, L328–L336](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L328-L336)).

## 2. Implement the change of coordinates with two small matrices

**Main body.** Section 3.1, Eqs. (2)–(3) and Figure 3 ([p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=4)), pairs $XP$ with $P^{-1}W^\top$ and factors $P=P_1\otimes P_2$. With PyTorch storing one output per weight row, the corrected weight is $WP^{-\top}$.

[flatquant/flat_utils.py, L13–L17](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/flat_utils.py#L13-L17) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
    init_shape = x.shape
    x = x.reshape(-1, hadL.shape[0], hadR.shape[0])
    x = torch.matmul(x, hadR)
    x = torch.matmul(hadL.T, x)
    return x.reshape(init_shape)
```

The function reshapes a row into $V$, computes $P_1^\top (V P_2)$, then flattens it. The dimension search expresses the input width as $(a-b)(a+b)$, starting with $a$ near its square root ([flatquant/function_utils.py, L11–L21](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/function_utils.py#L11-L21)). At width 4,096 the factors are both $64\times64$. The two forward matrices contain 8,192 entries versus 16,777,216 in the full transformation. These counts exclude the inverse factors, scaling and training state.

The default parameterization builds each factor from orthogonally parameterized matrices $U,V$ and a learned diagonal $s$ initialized to ones. The code uses QR-based initialization and the Cayley map ([flatquant/function_utils.py, L24–L32](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/function_utils.py#L24-L32), [flatquant/trans_utils.py, L57–L83](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/trans_utils.py#L57-L83)). A separate vector scales individual input channels.

[flatquant/trans_utils.py, L85–L96](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/trans_utils.py#L85-L96) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
    def forward(self, inp, inv_t=False):
        if self.add_diag and self.use_diag:
            if inv_t:
                inp = inp / self.diag_scale.to(inp)
            else:
                inp = inp * self.diag_scale.to(inp)
        if not self._eval_mode:
            matrix_u_left, matrix_u_right = self.linear_u_left.weight, self.linear_u_right.weight
            matrix_v_left, matrix_v_right = self.linear_v_left.weight, self.linear_v_right.weight
            linear_diag_left, linear_diag_right = self.linear_diag_left,  self.linear_diag_right
            if inv_t:
                linear_diag_left, linear_diag_right = 1 / linear_diag_left, 1 / linear_diag_right
```

For a row multiplied by $U\,\mathrm{diag}(s)V^\top$, replacing $s$ by $1/s$ gives the inverse transpose required by the weight rows. The shared channel scale is also reciprocated. The code directly divides by the learned entries, so the equivalence assumes nonzero scales ([flatquant/trans_utils.py, L97–L103](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/trans_utils.py#L97-L103)).

[flatquant/flat_linear.py, L48–L58](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/flat_linear.py#L48-L58) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
        if qa_trans is not None:
            weight = self.apply_trans(weight, qa_trans)
        # learnable weight clipping 
        if self.lwc:
            weight = self.apply_wclip(weight)
        if out_trans is not None:
            weight = out_trans(weight.T).T
        
        # quantize weight
        self.weight_quantizer.find_params(weight)
        weight = self.weight_quantizer(weight)
```

The order matters. Each output row gets two trainable clipping factors, initialized to $\mathrm{sigmoid}(4)\simeq0.982$ times its extrema. Clipping occurs after the input-side correction and before any value-side output transform ([flatquant/flat_linear.py, L14–L40](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/flat_linear.py#L14-L40)). The activation quantizer instead learns two scalar factors per quantizer and recomputes extrema along each input's last dimension ([flatquant/quant_utils.py, L53–L83](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/quant_utils.py#L53-L83), [flatquant/quant_utils.py, L85–L119](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/quant_utils.py#L85-L119)). Rounding uses a straight-through derivative. The symmetric four-bit clamp is $[-8,7]$, and the asymmetric one is $[0,15]$ ([flatquant/quant_utils.py, L3–L44](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/quant_utils.py#L3-L44)). Both return floating-point reconstructions for calibration.

## 3. Follow the transformed features across attention and the MLP

**Main body.** Section 3.2 ([p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=5)) places four transforms in attention and two in the feed-forward network. The separate roles explain why the inverse does not always sit immediately beside its matching transform.

The Q, K and V projections all receive the same transformed input. With `separate_vtrans` off, the value projection additionally transforms its output through its weight ([flatquant/model_tools/llama_utils.py, L139–L170](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L139-L170), [flatquant/model_tools/llama_utils.py, L181–L186](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L181-L186)). Key and query coordinates change later.

[flatquant/model_tools/llama_utils.py, L223–L228](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L223-L228) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids)
        # ---- here do the quantization ----
        if not self._ori_mode:
            query_states, key_states = self.quant_kcache(query_states, key_states)
            value_states = self.quant_vcache(value_states)
```

[flatquant/model_tools/llama_utils.py, L192–L199](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L192-L199) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
        if self.kcache_trans is not None:
            q = self.kcache_trans(q, inv_t=True)
            k = self.kcache_trans(k)
        if self.args.q_bits < 16:
            q = self.q_cache_quantizer(q).to(q)
        # TODO: by default do the per-head quantizaion for k-v-cache
        if self.args.k_bits < 16:
            k = self.k_cache_quantizer(k).to(q)
```

After rotary position embedding, a head's query becomes $qP_h^{-\top}$ and its key becomes $kP_h$. Their dot product is unchanged before rounding. The active command then rounds only the key of this pair. The value has already entered its own coordinate system before cache quantization. The cache update and head repetition come afterward ([flatquant/model_tools/llama_utils.py, L230–L236](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L230-L236)).

**What sets the group size?** Section 4.1 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=6)) specifies asymmetric groups of 128 matching head width. The wrapper passes `groupsize=-1` for all three cache quantizers ([flatquant/model_tools/llama_utils.py, L123–L131](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L123-L131)). A positive group size would raise an exception in the generic activation quantizer ([flatquant/quant_utils.py, L53–L60](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/quant_utils.py#L53-L60)). The tensor layout already puts head width last ([flatquant/model_tools/llama_utils.py, L210–L212](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L210-L212)), so one scale per such row gives 128 values here. Changing the two group-size flags alone would leave this reduction unchanged.

After attention, another matrix mixes the heads. The output projection uses inverse-transpose factors for this mixing and for the within-head value transform ([flatquant/model_tools/llama_utils.py, L275–L283](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L275-L283), [flatquant/model_tools/llama_utils.py, L288–L307](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L288-L307)). In the MLP, up and gate share a transformed input. The down transform follows the elementwise product of the up output and activated gate ([flatquant/model_tools/llama_utils.py, L47–L61](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L47-L61)).

## 4. Follow the target buffer and the gradient separately

**Main body.** Equation (4) in Section 3.1 ([p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=5)) minimizes the squared difference between original and quantized block outputs. Section 4.1 ([p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=6)) gives separate learning rates for transformations and clipping.

The calibration function disables the model cache, freezes parameters, selects FP16 autocast for LLaMA, and intercepts inputs at the first block ([flatquant/train_utils.py, L14–L29](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/train_utils.py#L14-L29), [flatquant/train_utils.py, L39–L72](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/train_utils.py#L39-L72)). Each block moves to the device and is cast to float before producing its targets ([flatquant/train_utils.py, L81–L96](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/train_utils.py#L81-L96)).

[flatquant/train_utils.py, L98–L104](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/train_utils.py#L98-L104) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
        layer.self_attn._ori_mode = True
        layer.mlp._ori_mode = True
        with torch.no_grad():
            for j in range(args.nsamples):
                fp_outs[j] = layer(fp_inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
        layer.self_attn._ori_mode = False
        layer.mlp._ori_mode = False
```

The original attention and MLP branches use the underlying projections, recording channel maxima for initialization ([flatquant/model_tools/llama_utils.py, L172–L179](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L172-L179), [flatquant/model_tools/llama_utils.py, L264–L265](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L264-L265), [flatquant/model_tools/llama_utils.py, L63–L76](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L63-L76)). The default initialization sets each channel multiplier to $\max(10^{-5},w_{\max}^{0.7}/x_{\max}^{0.3})$ with absolute maxima, pooling the corresponding projection rows for shared transforms ([flatquant/train_utils.py, L105–L111](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/train_utils.py#L105-L111), [flatquant/model_tools/llama_utils.py, L95–L104](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L95-L104), [flatquant/model_tools/llama_utils.py, L309–L315](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L309-L315), [flatquant/function_utils.py, L7–L8](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/function_utils.py#L7-L8)).

Only parameters matching the transformation, diagonal or clipping names are enabled. AdamW starts the first two groups at 0.005 and both types of clipping at 0.05. The cosine schedule spans $15\times(128/4)=480$ updates per block, with warmup disabled ([flatquant/train_utils.py, L114–L135](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/train_utils.py#L114-L135), [flatquant/function_utils.py, L40–L48](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/function_utils.py#L40-L48)).

[flatquant/train_utils.py, L144–L151](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/train_utils.py#L144-L151) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
                    quant_out = layer(fp_inps[index:index+args.cali_bsz,], attention_mask=attention_mask_batch, position_ids=position_ids)[0]
                    loss = loss_func(fp_outs[index:index+args.cali_bsz,], quant_out)
                    mse += loss.detach().cpu()
                    loss = loss / loss.clone().detach()
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                    scheduler.step()
```

The logged MSE is accumulated before normalization. For a finite positive batch loss $L$, the expression passed to backward has value one and gradient $\nabla L/L$ because its denominator is detached. This weights batches differently from raw MSE. There is no epsilon in this division if reconstruction is exact.

[flatquant/train_utils.py, L155–L158](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/train_utils.py#L155-L158) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
        fp_inps, fp_outs = fp_outs, fp_inps
        layers[i] = layer.to("cpu")
        flat_parameters[i] = get_paras_dict_by_name(layer, required_names=paras_name)
        torch.save(flat_parameters, os.path.join(args.exp_dir, f"flat_parameters.pth"))
```

The swap promotes **original block outputs** to the next block's inputs. The simulated quantized outputs affect the update but never become the following block's calibration inputs.

## 5. Distinguish fitted parameters, materialized matrices and rounded weights

**Main body.** Figure 3 and Section 3.2 ([p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=4), [p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=5)) separate the offline weight corrections and channel scaling from the online transformations.

The block loop writes `flat_parameters.pth`. The example also writes `flat_matrices.pth`, replacing the trainable factors by fixed forward and inverse-transpose matrices while retaining the channel scales and clipping parameters ([flatquant/trans_utils.py, L105–L116](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/trans_utils.py#L105-L116), [flatquant/flat_utils.py, L52–L93](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/flat_utils.py#L52-L93)). The entry point checks `--resume` first, then `--reload_matrix`, then calibration. Both load branches skip training ([main.py, L27–L39](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/main.py#L27-L39)).

[flatquant/model_tools/llama_utils.py, L88–L93](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/model_tools/llama_utils.py#L88-L93) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
        if self.down_trans is not None and self.down_trans.add_diag:
            up_weight = self.up_proj.linear.weight
            ori_dtype = up_weight.dtype
            up_weight = up_weight.to(torch.float64).T.mul(self.down_trans.diag_scale.to(torch.float64)).T
            self.up_proj.linear.weight.data = up_weight.to(ori_dtype)
            self.down_trans.use_diag = False
```

Multiplying the up-projection rows by the down transform's diagonal scales the product with the activated gate. That diagonal can then be disabled online. The diagonals before QKV and up/gate move into the respective normalization weights ([flatquant/flat_utils.py, L20–L39](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/flat_utils.py#L20-L39)). The linear wrappers fold their weight corrections and clipping in double precision, restore the original dtype and keep activation quantization in the evaluation forward pass ([flatquant/flat_linear.py, L75–L97](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/flat_linear.py#L75-L97)).

[gptq_utils.py, L296–L304](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/gptq_utils.py#L296-L304) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
            quantizer = WeightQuantizer()
            quantizer.configure(
                layer_weight_bits, perchannel=True, sym=not(args.w_asym), mse=args.gptq_mse
            )
            W = subset[name].weight.data
            w_dtype = W.dtype
            quantizer.find_params(W)
            subset[name].weight.data = quantizer.quantize(W).to(w_dtype)
            quantizers['model.layers.%d.%s' % (i, name)] = quantizer.cpu()
```

The default RTN branch visits the linear layers of each decoder block, recomputes per-row parameters and writes reconstructed weights back in their previous dtype ([main.py, L41–L51](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/main.py#L41-L51), [gptq_utils.py, L273–L295](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/gptq_utils.py#L273-L295)). The program evaluates WikiText-2 and C4 perplexity on complete 2,048-token windows, then runs the requested language tasks ([main.py, L59–L91](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/main.py#L59-L91), [flatquant/eval_utils.py, L5–L30](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/eval_utils.py#L5-L30)). This measures the simulated model. The ordinary script has no `--quantized_save` flag.

## 6. Follow an exported projection through the integer kernel

**Main body.** Section 3.3 ([p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=5)) describes a Triton kernel fusing the Kronecker transformation and activation quantization. Section 4.3 and Figure 4 ([p. 7](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=7), [p. 8](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=8)) report latency on an RTX 3090, using LLaMA-2-7B for the figure and lengths of 2,048 for prefill and 256 for decoding.

The September 2025 update adds a deployment example with `--quantized_save` ([README.md, L15–L16](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/README.md#L15-L16), [REALQUANT.md, L72–L93](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/REALQUANT.md#L72-L93)). For a weight with a matching quantizer, the exporter recovers integer codes from the rounded floating-point weight and stored scale ([flatquant/flat_utils.py, L97–L123](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/flat_utils.py#L97-L123)).

[flatquant/flat_utils.py, L125–L132](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/flat_utils.py#L125-L132) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
            if sym:
                param_quant = torch.clamp((param / scale).round(), -(maxq + 1), maxq)

            else:
                param_quant = torch.clamp((param / scale).round() + zero, 0, maxq)
            
            param_quant_int8 = param_quant.to(torch.int8)
            state_dict[name] = pack_i4(param_quant_int8).contiguous()
```

The export includes the quantizer tensors and writes safetensors shards, an index when needed, and a quantization configuration ([flatquant/flat_utils.py, L134–L160](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/flat_utils.py#L134-L160), [flatquant/flat_utils.py, L170–L202](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/flatquant/flat_utils.py#L170-L202)). The benchmark iterates a fixed model list. Its FlatQuant branch loads `./outputs/<model>/w4a4/exp`, renames keys, loads weights and quantizer tensors separately with `strict=False`, then shares transform buffers across QKV and across up/gate ([benchmarks/benchmark_model.py, L18–L24](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/benchmarks/benchmark_model.py#L18-L24), [benchmarks/benchmark_model.py, L450–L467](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/benchmarks/benchmark_model.py#L450-L467), [benchmarks/benchmark_model.py, L220–L261](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/benchmarks/benchmark_model.py#L220-L261)). Its success message alone cannot establish checkpoint completeness.

The online module passes the factors and clipping values to the Kronecker implementation ([deploy/nn/online_trans.py, L55–L67](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/nn/online_trans.py#L55-L67), [deploy/functional/online_trans.py, L113–L122](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/functional/online_trans.py#L113-L122)). Whether the intermediate stays inside one kernel depends on the first reshaped dimension $M$.

[deploy/kernels/kron_matmul.py, L203–L211](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/kernels/kron_matmul.py#L203-L211) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
    BLOCK_SIZE_M = 64
    # Allocates output.
    is_split = (M > BLOCK_SIZE_M)
    # is_split = True
    output_scale = torch.empty((B, 1), device=a.device, dtype=torch.float16)
    quant_res = torch.empty((B, M, N // 2), device=a.device, dtype=torch.uint8)
    
    if is_split:
        bmm_res = torch.empty((B, M, N), device=a.device, dtype=a.dtype)
```

At $M=64$ the two dot products, clipping, rounding and nibble packing run in a single kernel ([deploy/kernels/kron_matmul.py, L63–L86](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/kernels/kron_matmul.py#L63-L86), [deploy/kernels/kron_matmul.py, L90–L130](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/kernels/kron_matmul.py#L90-L130), [deploy/kernels/kron_matmul.py, L248–L266](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/kernels/kron_matmul.py#L248-L266)). For $M>64$ the implementation allocates an intermediate and launches a separate quantization kernel ([deploy/kernels/kron_matmul.py, L214–L245](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/kernels/kron_matmul.py#L214-L245)). The four-bit linear layer stores a byte per pair of input weights and a scale per output row ([deploy/nn/linear.py, L22–L34](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/nn/linear.py#L22-L34)).

[deploy/nn/linear.py, L44–L54](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/nn/linear.py#L44-L54) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
        assert type(x) == deploy.PackedQuantizedTensor #Quantized input is given
        x, scales_x = x.quantized_x, x.scales_x
        #shape_handler = ShapeHandler(quantized_x)
        #quantized_x = shape_handler.flatten(quantized_x)
        x = deploy.matmul(x, self.weight)
        #out = shape_handler.unflatten(
        #    deploy.sym_dequant(int_result, scales_x, self.weight_scales))
        if self.bias is not None:
            return deploy.sym_dequant(x, scales_x, self.weight_scales) + self.bias
        else:
            return deploy.sym_dequant(x, scales_x, self.weight_scales)
```

The deployed multiplication takes packed activations and weights. The output is rescaled with both sets of scales before a possible bias addition.

## 7. Separate cache storage from the inputs to prefill attention

**Main body.** Sections 3.2 and 4.1 ([p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=5), [p. 6](https://raw.githubusercontent.com/mlresearch/v267/main/assets/sun25l/sun25l.pdf#page=6)) describe head-wise transforms and asymmetric KV quantization. There are two differences between the simulated path and the deployment benchmark that matter for interpreting accuracy.

**Clipping.** The benchmark creates a four-bit paged cache with the key transform enabled ([deploy/transformers/modeling_llama.py, L298–L318](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/transformers/modeling_llama.py#L298-L318), [deploy/transformers/modeling_llama.py, L346–L360](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/transformers/modeling_llama.py#L346-L360)). Its update transforms the key and sets `self.lac` for FlatQuant ([deploy/transformers/kv_cache.py, L239–L261](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/transformers/kv_cache.py#L239-L261), [deploy/transformers/kv_cache.py, L265–L285](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/transformers/kv_cache.py#L265-L285)). The packing calls pass the clipping tensors but omit the switch.

[deploy/transformers/kv_cache.py, L288–L289](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/transformers/kv_cache.py#L288-L289) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
            key_states, k_scale, k_zero = asym_quantize_and_pack_i4(key_states, clip_factor_a_max = self.kclip_factor_a_max, clip_factor_a_min = self.kclip_factor_a_min) # lac = false / if we wnats to use lac for cached kv, use lac = True
            value_states, v_scale, v_zero = asym_quantize_and_pack_i4(value_states, clip_factor_a_max = self.vclip_factor_a_max, clip_factor_a_min = self.vclip_factor_a_min)
```

The function defaults to `lac=False`. Its active branch uses the observed range and a floating shift of $-x_{\min}$, bypassing the learned clipping multipliers ([deploy/transformers/kv_cache.py, L12–L51](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/transformers/kv_cache.py#L12-L51)). The deployment guide warns of symmetric-only support even though its example requests asymmetric K/V and this function uses asymmetric packing ([REALQUANT.md, L72–L93](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/REALQUANT.md#L72-L93)). The warning and executable path do not agree.

**Prefill versus decode.** The cache records floating-point K and V after the key transformation and before packing. It writes packed values into the pages during initialization ([deploy/transformers/kv_cache.py, L284–L301](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/transformers/kv_cache.py#L284-L301), [deploy/transformers/kv_cache.py, L328–L337](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/transformers/kv_cache.py#L328-L337)), then returns these tensors for the first attention calculation.

[deploy/transformers/kv_cache.py, L339–L342](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/transformers/kv_cache.py#L339-L342) · commit `9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1`

```python
            if key_states.dtype == torch.uint8 and self.trans.startswith("matmul"):
                return orig_key_states, orig_value_states # key_states_lac_only, value_states_lac_only # if we wants to use lac for prefill kv, use it
            else:
                return orig_key_states, orig_value_states
```

The tuple supplies **unpacked, pre-rounding** keys and values to FlashAttention. A subsequent one-token update instead appends to the pages and returns a callable that invokes the four-bit decoder ([deploy/transformers/modeling_llama.py, L119–L139](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/transformers/modeling_llama.py#L119-L139), [deploy/transformers/kv_cache.py, L343–L359](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/transformers/kv_cache.py#L343-L359), [deploy/transformers/kv_cache.py, L148–L167](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/deploy/transformers/kv_cache.py#L148-L167)). The simulated path had already rounded K and V for the current sequence. Thus a prefill perplexity test with the deployed cache and a simulated W4A4KV4 test need not measure the same errors.

**Verification limits.** The source, command defaults, excerpt ranges and factor counts were checked statically. The guide recommends `--random_mode` and a different historical checkout for the original latency experiment ([REALQUANT.md, L91–L93](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/REALQUANT.md#L91-L93), [benchmarks/benchmark_model.py, L490–L505](https://github.com/ruikangliu/FlatQuant/blob/9d88ffcb7d2c6bda59fb5c44dad36adc101aadb1/benchmarks/benchmark_model.py#L490-L505)). No downloaded code, checkpoint, calibration job or GPU benchmark was run. The trace establishes neither bitwise agreement nor a reproduced speedup.
