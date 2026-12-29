# PQQP | What actually changes when pruning and quantization swap places?

**Minjun Kim, Jaehyeon Choi, Hyunwoo Yang, Jongjin Kim, Jinho Song and U Kang.** *Prune-then-Quantize or Quantize-then-Prune? Understanding the Impact of Compression Order in Joint Model Compression*, ICLR 2026. [Conference manuscript](https://openreview.net/pdf?id=KWtOTMMvKU#page=1) · [Local extracted text](https://openreview.net/pdf?id=KWtOTMMvKU) · [Pinned source tree](https://github.com/snudatalab/PQQP/tree/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6)

Given a pretrained model, fixed pruning fraction and bit widths, the study compares both orders of the same two operations. Its proposed predictor uses the damage each operation causes in isolation. The released Llama example supplies one execution of one order. Its rotation, pruning calibration and checkpoint timing determine what a paired comparison would mean.

**Execution path.** [README.md, L28–L42](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/README.md#L28-L42) points to `src/scripts/run.sh` in `ptq/codebases/git-clones/snudatalab/PQQP/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6`. The script contains a placeholder model path. This trace follows its Llama branch and the reverse-order flag in the same entry point.

## 1. Define the comparison before running either order

**Main body.** [§3.1, Problem 1, p. 3](https://openreview.net/pdf?id=KWtOTMMvKU#page=3) maximizes a higher-is-better score $M$ over permutations. [§3.2, Definitions 3–4, p. 4](https://openreview.net/pdf?id=KWtOTMMvKU#page=4) maps a single method to the quantization ratio giving the same score by interpolation. For pruning $P$ and quantization $Q$ the advantage of applying $Q$ first is

$$A_{Q\to P}=M(P(Q(\phi)))-M(Q(P(\phi))).$$

[§3.3, Hypothesis 1, p. 5](https://openreview.net/pdf?id=KWtOTMMvKU#page=5) predicts this advantage grows as $M(Q(\phi))-M(P(\phi))$ grows. Hence the predictor requires two single-method scores and the advantage requires both joint scores. With negative perplexity as $M$, the advantage equals the raw perplexity of pruning first minus that of quantizing first. [§5.1, p. 7](https://openreview.net/pdf?id=KWtOTMMvKU#page=7)

**Released code.** [src/scripts/run.sh, L1–L19](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/scripts/run.sh#L1-L19) sets 10% pruning, four bits for weights, activations, keys and values, and selects Hadamard rotation with clipped round-to-nearest weights.

[src/scripts/run.sh, L20–L23](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/scripts/run.sh#L20-L23)

```bash
        --save_qmodel_path quarot \
        --prune_ratio $prune_ratio \
        --prune_method sparsegpt \
        --prune_before_quant \
```

The parser forbids both order flags together. The entry point returns one raw perplexity and optional task scores. Forming the paired differences, sweeping quantization strengths and interpolating equivalent ratios remain external to that call. [src/utils.py, L140–L148](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/utils.py#L140-L148) [src/utils.py, L212–L216](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/utils.py#L212-L216) [src/main.py, L134–L173](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/main.py#L134-L173)

## 2. Establish the shared basis, then choose when to prune

**Main body.** [§2, p. 3](https://openreview.net/pdf?id=KWtOTMMvKU#page=3) writes quantization error as $Q(W)Q(X)-WX$. [§5.2, Fig. 5, p. 8](https://openreview.net/pdf?id=KWtOTMMvKU#page=8) separately discusses how Hadamard rotation can alter the entries selected for pruning.

**Released code.** The example seeds the run, loads a Llama model with a 2,048-token context and folds normalization into adjacent weights. Both orders rotate embeddings, head, attention and MLP weights before the first pruning branch. [src/utils.py, L57–L63](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/utils.py#L57-L63) [src/model_utils.py, L45–L54](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/model_utils.py#L45-L54) [src/model_utils.py, L83–L93](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/model_utils.py#L83-L93) [src/rotation_utils.py, L37–L76](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/rotation_utils.py#L37-L76) [src/rotation_utils.py, L85–L90](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/rotation_utils.py#L85-L90) [src/rotation_utils.py, L184–L218](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/rotation_utils.py#L184-L218)

[src/main.py, L23–L28](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/main.py#L23-L28)

```python
    if args.rotate:
        rotation_utils.fuse_layer_norms(model)
        rotation_utils.rotate_model(model, args)
        utils.cleanup_memory(verbos=True)
            
        quant_utils.add_actquant(model) # Add Activation Wrapper to the model
```

The driver enables online transforms for MLP down and attention output projections. Activation wrappers are already present, although their low-bit configuration comes later. [src/main.py, L29–L45](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/main.py#L29-L45) [src/quant_utils.py, L194–L224](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/quant_utils.py#L194-L224)

[src/main.py, L48–L49](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/main.py#L48-L49)

```python
    if args.prune_before_quant and args.prune_ratio > 0:
        model = prune_utils.prune_model(model, args, after=False)
```

[src/main.py, L130–L131](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/main.py#L130-L131)

```python
    if args.prune_after_quant and args.prune_ratio > 0:
        model = prune_utils.prune_model(model, args, after=True)
```

The two flags move the pruning call across weight rounding and activation/KV configuration. Rotation stays first in both runs. The `after` argument itself does not alter the mask routine. The pruning dispatcher recognizes only `sparsegpt` and otherwise raises, even though the parser also accepts Wanda and SLEB among its names. The paper covers a broader set of methods. [§5.1, p. 7](https://openreview.net/pdf?id=KWtOTMMvKU#page=7) [src/prune_utils.py, L95–L114](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/prune_utils.py#L95-L114) [src/prune_utils.py, L237–L256](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/prune_utils.py#L237-L256) [src/utils.py, L144–L146](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/utils.py#L144-L146)

## 3. Identify the data used to select the mask

**Main body.** [§4, Assumption 1, p. 5](https://openreview.net/pdf?id=KWtOTMMvKU#page=5) uses independent layer reconstruction errors to analyze order. [§5.2, p. 7](https://openreview.net/pdf?id=KWtOTMMvKU#page=7) pairs SparseGPT and QuaRot. The exact input each projection sees during pruning is a code-level choice.

**Released code.** The driver converts the blocks to wrappers reusing the attention, MLP and normalization modules. The pruning loader receives `args.eval_dataset` with `eval_mode=False`. This requests the training split of WikiText-2 using a default 128 random token windows. The command's `--nsamples` and `--cal_dataset` are passed separately in the optional GPTQ branch. [src/prune_utils.py, L300–L312](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/prune_utils.py#L300-L312) [src/prune_utils.py, L491–L499](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/prune_utils.py#L491-L499) [src/prune_utils.py, L95–L114](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/prune_utils.py#L95-L114) [src/data_utils.py, L5–L28](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/data_utils.py#L5-L28) [src/data_utils.py, L97–L105](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/data_utils.py#L97-L105) [src/main.py, L61–L70](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/main.py#L61-L70)

There are two first-block capture loops. The second resets the first one's inputs. Its catcher appends a hidden state and raises `ValueError`. The loop breaks on that exception, so successful capture leaves just one example. [src/prune_utils.py, L122–L164](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/prune_utils.py#L122-L164) [src/prune_utils.py, L175–L187](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/prune_utils.py#L175-L187)

[src/prune_utils.py, L189–L196](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/prune_utils.py#L189-L196)

```python
        layers[0] = Catcher(layers[0])
        for batch in calibloader:
            try:
                batch = tuple(t.to(dev) for t in batch)
                model(batch[0])
            except ValueError:
                break
        layers[0] = layers[0].module
```

The outer block loop advances a separate `hidden_states` tensor. For each inner linear layer the hook is instead triggered by replaying the same initial block input, even at depth. Earlier weight edits within that block can affect subsequent hooked inputs. [src/prune_utils.py, L200–L222](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/prune_utils.py#L200-L222) [src/prune_utils.py, L231–L241](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/prune_utils.py#L231-L241)

[src/prune_utils.py, L224–L229](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/prune_utils.py#L224-L229)

```python
                with torch.no_grad():
                    _ = layer(
                        inps[0].to(dev),
                        attention_mask=attention_mask,
                        position_ids=position_ids
                    )
```

## 4. Check what the SparseGPT-labelled routine actually removes

**Main body.** [§4, Fig. 2 and Definition 6, p. 6](https://openreview.net/pdf?id=KWtOTMMvKU#page=6) explains interference when pruning removes only part of a quantization unit. Here a weight has one output row and one input column. Each output row will share a scale.

**Released code.** Flattened token activations give $H=2XX^\top/T$ for $T$ tokens written as columns. The pruner zeros dead input columns, adds 1% of the mean diagonal plus $0.01I$ as damping and obtains the full inverse. It traverses 128-column blocks. [src/sparsegpt_utils.py, L15–L31](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/sparsegpt_utils.py#L15-L31) [src/sparsegpt_utils.py, L33–L59](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/sparsegpt_utils.py#L33-L59)

[src/sparsegpt_utils.py, L61–L69](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/sparsegpt_utils.py#L61-L69)

```python
                w = W1[:, i]
                d = Hinv1[i, i]
                scores = (w / d) ** 2
                k = int(scores.numel() * (1 - sparsity))
                if k < 1:
                    continue
                threshold = torch.topk(scores, k)[0][-1]
                mask = scores >= threshold
                W1[:, i] = w * mask.float()
```

For a fixed input column $j$, every row shares the same positive divisor $d=(H^{-1})_{jj}$. Ranking $(w_{ij}/d)^2$ over output rows therefore gives the same order as ranking absolute weight in exact arithmetic. The threshold retains ties and can leave more than $k$ entries. A zero $k$ skips pruning that column. No error from an eliminated entry is propagated to other columns in this routine. [src/sparsegpt_utils.py, L56–L74](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/sparsegpt_utils.py#L56-L74)

This explains a concrete source of order dependence. Rounding first can create ties and exact zeros across a column. Pruning first can instead remove an entry that would have affected the subsequently fitted row scale. Both can alter the actual fraction of zeros at the same nominal pruning setting.

## 5. Round weights and configure inference

**Main body.** [§5.1, p. 7](https://openreview.net/pdf?id=KWtOTMMvKU#page=7) separates rotation with rounding from rotation with OPTQ updates. [§4, Assumption 2, p. 6](https://openreview.net/pdf?id=KWtOTMMvKU#page=6) models symmetric output errors centered at the original value. A symmetric code range alone does not establish that statistical assumption.

**Released code.** `--w_rtn` selects the layerwise RTN function. It forbids groups, operates on the decoder's linear layers and fits per-output-row scales. Removing that switch would select a different solver with activation hooks and within-block and later-block updates. [src/main.py, L52–L73](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/main.py#L52-L73) [src/gptq_utils.py, L261–L290](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/gptq_utils.py#L261-L290) [src/gptq_utils.py, L222–L238](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/gptq_utils.py#L222-L238) [src/gptq_utils.py, L106–L117](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/gptq_utils.py#L106-L117)

[src/gptq_utils.py, L282–L289](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/gptq_utils.py#L282-L289)

```python
            quantizer = quant_utils.WeightQuantizer()
            quantizer.configure(
                layer_weight_bits, perchannel=True, sym=not(args.w_asym), mse=args.w_clip
            )
            W = subset[name].weight.data
            quantizer.find_params(W)
            subset[name].weight.data = quantizer.quantize(W).to(
                next(iter(layer.parameters())).dtype)
```

For four bits, the initial symmetric scale is the row's absolute maximum, floored at $10^{-5}$, divided by seven. The clipping loop tries 80 multipliers from 1.00 down to 0.21. Although the switch is named `mse`, the row objective sums absolute reconstruction errors raised to 2.4. The winning scale is applied with nearest rounding, clamping to $[-8,7]$ and rescaling. The stored weight has the layer's floating dtype. [src/quant_utils.py, L243–L279](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/quant_utils.py#L243-L279) [src/quant_utils.py, L287–L312](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/quant_utils.py#L287-L312) [src/quant_utils.py, L324–L330](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/quant_utils.py#L324-L330)

[src/quant_utils.py, L304–L308](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/quant_utils.py#L304-L308)

```python
                q -= x
                q.abs_()
                q.pow_(self.norm)
                err = torch.sum(q, 1)
                tmp = err < best
```

[src/quant_utils.py, L30–L35](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/quant_utils.py#L30-L35)

```python
def sym_quant(x, scale, maxq):
    scale = scale.to(x.device)
    q = torch.clamp(torch.round(x / scale), -(maxq+1), maxq)
    return q, scale
def sym_dequant(q, scale):
    return scale * q
```

The driver saves weights and weight quantizers **before** setting activation, value and key quantization and before the optional post-quantization pruning call. Consequently the example's checkpoint includes pruning in the first order. Its reverse-order counterpart at this save site lacks the later mask. The parser generates the same path from the model and quantization flags unless the save name is changed. [src/utils.py, L190–L196](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/utils.py#L190-L196) [src/utils.py, L207–L210](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/utils.py#L207-L210) [src/main.py, L81–L131](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/main.py#L81-L131)

[src/main.py, L75–L77](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/main.py#L75-L77)

```python
        if args.save_qmodel_path:
            save_dict["model"] = model.state_dict()
            torch.save(save_dict, args.save_qmodel_path)
```

The runtime wrappers fit fresh per-token input scales, skip the language head input and additionally round value outputs. After rotary position encoding, the attention wrapper applies a normalized Hadamard transform to queries and keys, then rounds the keys. Its default reshape uses the model's hidden width. When the key width is smaller under grouped-query attention, one scale can span multiple tokens if the reshape succeeds. [src/utils.py, L84–L101](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/utils.py#L84-L101) [src/utils.py, L122–L136](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/utils.py#L122-L136) [src/main.py, L81–L127](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/main.py#L81-L127) [src/quant_utils.py, L132–L152](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/quant_utils.py#L132-L152) [src/rotation_utils.py, L253–L279](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/rotation_utils.py#L253-L279)

[src/quant_utils.py, L219–L224](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/quant_utils.py#L219-L224)

```python
        if self.quantizer.bits < 16:
            self.quantizer.find_params(x)
            x = self.quantizer(x).to(x_dtype)
            self.quantizer.free()

        x = self.module(x).to(x_dtype)
```

## 6. Read the score at the end of the selected order

**Main body.** [§5.1, p. 7](https://openreview.net/pdf?id=KWtOTMMvKU#page=7) specifies WikiText-2 as the language-model metric source.

**Released code.** Evaluation uses the test split, captures first-layer inputs, replays decoder blocks and applies the final normalization and head. It exponentiates mean next-token cross-entropy. [src/data_utils.py, L12–L15](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/data_utils.py#L12-L15) [src/eval_utils.py, L65–L92](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/eval_utils.py#L65-L92) [src/eval_utils.py, L111–L132](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/eval_utils.py#L111-L132) [src/eval_utils.py, L141–L168](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/eval_utils.py#L141-L168)

[src/eval_utils.py, L158–L165](https://github.com/snudatalab/PQQP/blob/4658c4eac0a9e1ea1d52b80455b52bc0eaeb36a6/src/eval_utils.py#L158-L165)

```python
        lm_logits = model.lm_head(hidden_states)
        shift_logits = lm_logits[:, :-1, :]
        shift_labels = input_ids[i][:, 1:]
        loss = loss_fct(shift_logits.permute(0, 2, 1), shift_labels)
        neg_log_likelihood = loss.float().mean(dim=1)
        nlls.append(neg_log_likelihood)
    nlls_tensor = torch.cat(nlls)
    ppl = torch.exp(nlls_tensor.mean())
```

**Verification boundary.** The trace follows the example and the corresponding order switch in the pinned Llama implementation. It establishes the operand order and the in-memory floating-point simulation. No downloaded code or model was run. The paired metrics, compression ratios in actual bytes, other paper baselines, vision experiments and the general hypothesis remain unverified by this trace.
