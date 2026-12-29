# SubSpec | How does a quantized proposal become an exact target continuation?

**Pei-Shuo Wang, Jian-Jia Chen, Chun-Che Yang, Chi-Chih Chang, Ning-Chi Huang, Mohamed S. Abdelfattah and Kai-Chiang Wu.** *Speculate Deep and Accurate: Lossless and Training-Free Acceleration for Offloaded LLMs via Substitute Speculative Decoding*, NeurIPS 2025. [Paper](https://proceedings.neurips.cc/paper_files/paper/2025/file/4e32ca54ae8a3a0ea4c1fd3663f73b0f-Paper-Conference.pdf) · [Local manuscript](https://proceedings.neurips.cc/paper_files/paper/2025/file/4e32ca54ae8a3a0ea4c1fd3663f73b0f-Paper-Conference.pdf)

**Release.** [NYCU-EDgeAi/subspec at `25366acd2bdecd4b51a9a5170b34f1b1feb98354`](https://github.com/NYCU-EDgeAi/subspec/tree/25366acd2bdecd4b51a9a5170b34f1b1feb98354) is checked out at `ptq/codebases/git-clones/NYCU-EDgeAi/subspec/HEAD`. This follows the Qwen2.5-7B offloading experiment, version one, with greedy target decoding and exact verification. Low-bit weights affect the candidates. The target determines which token can be emitted at each visited node.

## 1. Resolve the model and the memory constraint

**Main body.** [§3, pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2025/file/4e32ca54ae8a3a0ea4c1fd3663f73b0f-Paper-Conference.pdf#page=4) motivates trading several inexpensive resident draft steps for a longer accepted path per expensive offloaded target pass. [§4.1 and Figure 3, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/4e32ca54ae8a3a0ea4c1fd3663f73b0f-Paper-Conference.pdf#page=6) build the draft from the target itself, keeping resident parameters shared and constructing low-bit substitutes for offloaded projections.

[The CLI loads method, YAML and command-line overrides](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/run/main.py#L484-L512). [The `subspec_sd` registration](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/run/core/presets.py#L139-L154) selects the SubSpec generator, its draft model and a shared cache. [The experiment sets an 8 GiB limit, 2,048-token maximum and Qwen2.5-7B-Instruct](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/configs/exp_offloading/subspec_sd_qwen_7b.yaml#L1-L10).

[configs/exp_offloading/subspec_sd_qwen_7b.yaml, L12–L20](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/configs/exp_offloading/subspec_sd_qwen_7b.yaml#L12-L20) · commit `25366acd2bdecd4b51a9a5170b34f1b1feb98354`

```yaml
generator_kwargs:
  prefill_chunk_size: 256
  verify_method: exact
  verify_kwargs: {}

draft_params:
  temperature: 0.2
  max_depth: 48
  topk_len: 6
```

These settings match the greedy temperature, six candidates per level and depth 48 in [§5.1, pp. 8–9](https://proceedings.neurips.cc/paper_files/paper/2025/file/4e32ca54ae8a3a0ea4c1fd3663f73b0f-Paper-Conference.pdf#page=9). [The builder uses the requested memory fraction and starts the offloaded target on CPU](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/run/core/builder.py#L82-L104). [Its compilation branch skips the offloaded target](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/run/core/builder.py#L292-L316) despite the [max-autotune configuration](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/configs/exp_offloading/subspec_sd_qwen_7b.yaml#L22-L27).

## 2. Construct substitutes before installing the transfer hooks

[specdecodes/models/draft_models/subspec_sd.py, L13–L17](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/draft_models/subspec_sd.py#L13-L17) · commit `25366acd2bdecd4b51a9a5170b34f1b1feb98354`

```python
    model_memo = {}
    for _, param in model.named_parameters():
        model_memo[id(param)] = param
    for _, buf in model.named_buffers():
        model_memo[id(buf)] = buf
```

[Deep copying with this memo](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/draft_models/subspec_sd.py#L20-L21) creates separate module structures with shared parameter and buffer objects. [The draft constructor starts from the target](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/draft_models/subspec_sd.py#L39-L46). [The recipe is applied after both exist](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/run/core/builder.py#L325-L349), quantizing the draft before attaching the target offloader.

[specdecodes/helpers/recipes/subspec/hqq_4bit_postspec.py, L21–L27](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/recipes/subspec/hqq_4bit_postspec.py#L21-L27) · commit `25366acd2bdecd4b51a9a5170b34f1b1feb98354`

```python
        attn_quant_config = BaseQuantizeConfig(nbits=4, group_size=64, axis=1)
        mlp_quant_config = BaseQuantizeConfig(nbits=4, group_size=64, axis=1)

        layer_cnt = len(target_model.model.layers)
        quant_start = 0
        quant_end = layer_cnt
        for i in range(quant_start, quant_end):
```

[The loop lists Q, K, V, O, gate, up and down projections in every decoder block](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/recipes/subspec/hqq_4bit_postspec.py#L28-L34). [The device map](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/recipes/subspec/hqq_4bit_postspec.py#L36-L49) sends those target modules to CPU and the remaining parameters and buffers to the compute device.

[specdecodes/helpers/recipes/subspec/hqq_4bit_postspec.py, L39–L42](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/recipes/subspec/hqq_4bit_postspec.py#L39-L42) · commit `25366acd2bdecd4b51a9a5170b34f1b1feb98354`

```python
            if layer_name in quant_config:
                device_map[layer_name] = "cpu"
            else:
                device_map[layer_name] = device
```

The four-bit groups of 64 along axis one match [§5.1, p. 8](https://proceedings.neurips.cc/paper_files/paper/2025/file/4e32ca54ae8a3a0ea4c1fd3663f73b0f-Paper-Conference.pdf#page=8). The extent of sharing is specific to this recipe. Although [the builder supplies a CPU budget argument](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/run/core/builder.py#L329-L337), this mapping uses the entire range of decoder indices. Embeddings and norms can stay shared. The recipe does not choose an initial subset of complete decoder blocks to retain according to available memory.

[The HQQ adapter uses full module paths](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/quantizers/hqq/hf/base.py#L18-L27) and [replaces selected linears in the draft](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/quantizers/hqq/hf/base.py#L40-L54).

[specdecodes/helpers/quantizers/hqq/hf/base.py, L184–L190](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/quantizers/hqq/hf/base.py#L184-L190) · commit `25366acd2bdecd4b51a9a5170b34f1b1feb98354`

```python
            if quant_config is not None:
                out_module = HQQLinear(
                    linear_layer,
                    quant_config,
                    compute_dtype=compute_dtype,
                    device=current_device,
                )
```

[The ordinary activation mode is FP16](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/quantizers/hqq/__init__.py#L65-L76) and [inference preparation requests GemLite](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/quantizers/hqq/__init__.py#L112-L120). HQQ performs the actual fitting externally. This release shows which operands and group settings it receives. The precise external optimization iterations and packed layout remain unverified.

## 3. Reuse GPU storage while the target runs

**Main body.** [§4.3, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/4e32ca54ae8a3a0ea4c1fd3663f73b0f-Paper-Conference.pdf#page=7) proposes cross-layer prefetch and buffer reuse. [The offloader groups CPU modules by names with layer numbers removed](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/offloaders/prefetch_offloader_postspec.py#L151-L161).

[specdecodes/helpers/offloaders/prefetch_offloader_postspec.py, L163–L168](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/offloaders/prefetch_offloader_postspec.py#L163-L168) · commit `25366acd2bdecd4b51a9a5170b34f1b1feb98354`

```python
                pinned = []
                for i, p in enumerate(get_tensors(layer)):
                    pinned.append(ChunkedPinMemory(p.data))
                    p.data = tensor_cache[trimmed][i]
                    
                self.cpu_tensors[name] = pinned
```

Thus each managed layer retains its own host copy while matching projections can reuse GPU storage. [The first projection is staged immediately](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/offloaders/prefetch_offloader_postspec.py#L79-L91). [Forward pre-hooks initiate the next transfer, wrapping the last back to the first](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/offloaders/prefetch_offloader_postspec.py#L131-L145). [Gate, up and down use a grouped kickoff](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/offloaders/prefetch_offloader_postspec.py#L101-L126).

[specdecodes/helpers/offloaders/prefetch_offloader_postspec.py, L176–L184](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/offloaders/prefetch_offloader_postspec.py#L176-L184) · commit `25366acd2bdecd4b51a9a5170b34f1b1feb98354`

```python
        def hook(module, inputs):
            with torch.cuda.stream(self.stream):
                for p, c in zip(get_tensors(next_layer), cpu_params):
                    # p.data.copy_(c)
                    c.copy_to(p.data, non_blocking=True)

                evt = torch.cuda.Event(blocking=False, interprocess=False)
                evt.record(self.stream)
                self._copy_event_by_module[next_layer] = evt
```

[The consumer waits for the recorded event](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/offloaders/prefetch_offloader_postspec.py#L193-L207). There is an additional [conditional opportunity for draft work during pending transfers](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/helpers/offloaders/prefetch_offloader_postspec.py#L223-L232). [The draft checks whether speculation has started and limits these extra steps](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/draft_models/subspec_sd.py#L128-L146). The selected generator hands the already constructed tree to verification. The presence of this hook alone cannot establish a deeper verified tree or measured transfer overlap.

## 4. Prefill once and build the tree

[The generator requires a single example and passes the same cache manager to the draft](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/generators/subspec_sd.py#L40-L57). [Chunking begins at the committed length](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/generators/base.py#L222-L248). [Intermediate chunks update the target cache and the last returns one logit row](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/generators/base.py#L251-L263). This implements the 256-token prefill option from [§4.3, p. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/4e32ca54ae8a3a0ea4c1fd3663f73b0f-Paper-Conference.pdf#page=7).

[specdecodes/models/generators/subspec_sd.py, L74–L79](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/generators/subspec_sd.py#L74-L79) · commit `25366acd2bdecd4b51a9a5170b34f1b1feb98354`

```python
        with nvtx.annotate("sample"):
            sampled_tokens = self._sample_token(next_token_logits, logits_processor, do_sample)

        with nvtx.annotate("state_update"):
            input_ids = torch.cat([input_ids, sampled_tokens], dim=-1)
            cache_position = torch.arange(org_input_len, org_input_len+self.draft_params.max_verify_tokens, dtype=torch.long, device=input_ids.device)
```

The sampled target continuation becomes the root. [The draft processes only that one token on the shared history](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/draft_models/subspec_sd.py#L64-L84). It [starts with parent probability one](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/draft_models/subspec_sd.py#L86-L93) and [expands another D − 1 levels](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/draft_models/subspec_sd.py#L111-L126).

**Main body.** [§4.2, pp. 6–7 and Figure 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/4e32ca54ae8a3a0ea4c1fd3663f73b0f-Paper-Conference.pdf#page=7) sharpen the draft distribution before multiplying by cumulative parent scores, reducing competition from paths that began with a weak alternative.

[specdecodes/models/draft_models/classic_sd.py, L12–L16](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/draft_models/classic_sd.py#L12-L16) · commit `25366acd2bdecd4b51a9a5170b34f1b1feb98354`

```python
        logits = self.model(input_ids, *model_args, **kwargs).logits
        if with_softmax:
            logits = torch.softmax(logits/self.draft_params.temperature, dim=-1)
            
        return logits
```

[specdecodes/models/draft_models/base.py, L300–L305](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/draft_models/base.py#L300-L305) · commit `25366acd2bdecd4b51a9a5170b34f1b1feb98354`

```python
        torch.mul(sampled_probs, parent_probs.unsqueeze(-1), out=buf)
        flattened_probs = buf.view(batch_size, -1)
        topk_probs, topk_indices = torch.topk(flattened_probs, k, dim=1, sorted=True)
        parent_indices = (topk_indices // vocab_size).long()
        token_ids = (topk_indices % vocab_size).long()
        return token_ids, topk_probs, parent_indices
```

Temperature 0.2 multiplies draft logits by five. Flattening across all leaves and vocabulary items selects six children **in total** per depth. Quotient and remainder recover parent and token. [Each iteration updates the branch mask and advances logical positions by one but physical positions by six](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/draft_models/classic_sd.py#L85-L118). [The verification capacity](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/utils/utils.py#L9-L17) is 48 × 6 + 1 = 289 including the root.

## 5. Verify against the full target and compact its cache entries

[Depth determines position IDs and the tree supplies a branch-specific mask](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/generators/classic_sd.py#L72-L89). [The target runs one forward on the flattened tree at the reserved cache positions](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/generators/classic_sd.py#L91-L109). This revisits the tentative draft locations with target states, as depicted in [Figure 3, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/4e32ca54ae8a3a0ea4c1fd3663f73b0f-Paper-Conference.pdf#page=6). [The selected exact verifier](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/utils/tree_verify.py#L46-L64) starts at the root.

[specdecodes/models/generators/classic_sd.py, L111–L116](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/generators/classic_sd.py#L111-L116) · commit `25366acd2bdecd4b51a9a5170b34f1b1feb98354`

```python
    def _verify_step(self, p, token_ids, logits_processor, do_sample):
        sampled_token_id = p.argmax() if not do_sample else p.multinomial(1).squeeze(-1)
        if torch.any(sampled_token_id == token_ids):
            return sampled_token_id, None
        else:
            return None, sampled_token_id
```

Greedy verification compares the target's own maximum to the available children. [A match advances down precisely that branch and records the current parent index](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/utils/tree_verify.py#L72-L94). On a miss, [the target token becomes the bonus token](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/utils/tree_verify.py#L97-L105). A leaf can also yield a fresh target prediction. This explains why a bad substitute changes accepted length without authorizing a mismatched token. The [optional lossy verifier](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/README.md#L91-L105) changes that property.

[specdecodes/models/generators/subspec_sd.py, L120–L124](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/generators/subspec_sd.py#L120-L124) · commit `25366acd2bdecd4b51a9a5170b34f1b1feb98354`

```python
                with nvtx.annotate("kv_reorder"):
                    past_key_values.reorder_cache_with_offset(hidden_indices, offset=prev_kv_len, new_chunk_len=self.draft_params.max_verify_tokens, dim=2)
                    past_key_values.seq_len += hidden_indices.shape[0]
                    if finished:
                        past_key_values.seq_len -= prune_tokens
```

[The static cache computes source offsets inside the tree and destinations immediately after the prefix](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/utils/cache_utils.py#L185-L196). It copies both K and V in the accepted order.

[specdecodes/models/utils/cache_utils.py, L202–L208](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/utils/cache_utils.py#L202-L208) · commit `25366acd2bdecd4b51a9a5170b34f1b1feb98354`

```python
            k_cat.index_copy_(dim+1, reorder_dest, k_cat.index_select(dim+1, reorder_src))
            v_cat.index_copy_(dim+1, reorder_dest, v_cat.index_select(dim+1, reorder_src))
            
            # Scatter the updated results back.
            for j, i in enumerate(indices):
                self.key_cache[i].copy_(k_cat[j])
                self.value_cache[i].copy_(v_cat[j])
```

The selected indices correspond to states that have already produced a prediction. The final fresh token can become the next root. [The manager tracks committed length independently of storage](https://github.com/NYCU-EDgeAi/subspec/blob/25366acd2bdecd4b51a9a5170b34f1b1feb98354/specdecodes/models/utils/cache_utils.py#L41-L56), so the static allocation need not shrink after rejection.

**Evidence boundary.** This is a source trace of the exact Qwen recipe. The target checkpoint is loaded afresh and the substitutes are built during setup. No external HQQ kernel, actual GPU residency, numerical agreement with serial generation or transfer timing was tested.
