# 262 · KVzip: Query-Agnostic KV Cache Compression with Context Reconstruction

[NeurIPS 2025 manuscript](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf) · [Local manuscript text](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf) · [snu-mllab/KVzip at `5d8472975d286e3da6b52178af39d18904330c0d`](https://github.com/snu-mllab/KVzip/tree/5d8472975d286e3da6b52178af39d18904330c0d)

## Compress the document before seeing a question

[Figure 4, p. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=3) starts with a context cache that should serve many future questions. The model is asked to repeat the document while the original document is still in the cache. A key-value pair earns a high score if any reconstruction query depends strongly on it. No future task query enters this importance estimate.

The example at [README.md L43–56](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/README.md#L43-L56) constructs the Qwen2.5 model, scores this context and requests a retained fraction of 0.3. The ordinary constructor defaults to `evict`. The QServe and Gemma3 overrides are separate cases ([model/wrapper.py L63–79](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L63-L79)). The cache factory distinguishes physical eviction from the retain variant ([model/wrapper.py L153–162](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L153-L162)).

[model/wrapper.py L179–186](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L179-L186)

```python
        if type(ctx_ids) == str:
            ctx_ids = self.encode(ctx_ids)
        prefill_ids = torch.cat([self.sys_prompt_ids, ctx_ids], dim=1)
        evict_range = (self.sys_prompt_ids.shape[1], prefill_ids.shape[1])

        kv = self._init_kv(evict_range=evict_range)  # do not evict system prompt KV
        kv.ctx_ids = ctx_ids
        kv.prefill_ids = prefill_ids
```

[model/wrapper.py L189–195](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L189-L195)

```python
        for input_ids in tqdm(chunk_fn(prefill_ids, prefill_chunk_size), desc="Prefill"):
            self.__call__(input_ids, kv, update_cache=True)

        if do_score:
            # KV importance scoring
            self.scoring(kv, ctx_ids, load_score=load_score)
        return kv
```

The system prompt contributes to attention but falls outside the eviction interval. The wrapper records both the original context IDs and the complete input IDs. The first pass updates the persistent cache in chunks of up to 16,000 tokens ([model/wrapper.py L170–178](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L170-L178)). This size is different from the scoring chunk size.

## Supply the repeat rather than sampling it

[Section 3.2, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=4) appends the instruction followed by the known target. Because the answer is available, the model can process all target positions causally in a forward pass. [Figure 7 and §3.4, p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=5) limit the size of the explicit score calculation by partitioning the context. The release defaults to 2,000 tokens per scoring chunk with eight tokens of previous context ([model/wrapper.py L197–206](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L197-L206)).

[model/wrapper.py L209–219](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L209-L219)

```python
        for i, a_ids in enumerate(chunked_inputs):
            if i == 0:
                prompt = f"\n\nRepeat the previous context exactly."
                q_ids = self.encode(prompt)
            else:
                prompt = f"\n\nRepeat the part of the previous context exactly, starting with "
                q_ids = self.encode(prompt)
                postfix_prev = chunked_inputs[i - 1][:, -prev_postfix_size:]
                q_ids = torch.cat([q_ids, postfix_prev], dim=1)

            input_ids.append((a_ids, torch.cat([q_ids, self.postfix_ids, a_ids], dim=1)))
```

The first chunk uses the direct repeat instruction. Later chunks put the preceding eight-token suffix into the prompt. Each input also includes a template postfix. The next loop marks exactly which original positions correspond to this reconstruction.

[model/wrapper.py L232–245](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L232-L245)

```python
        if not load_score:
            kv.init_score()
            start_idx_tmp = kv.start_idx

            kv.end_idx = 0
            input_ids = self.self_task(ctx_ids)
            for i, (prefill_ids_p,
                    repeat_ids_p) in enumerate(tqdm(input_ids, desc=f"Importance scoring")):
                kv.end_idx = kv.start_idx + prefill_ids_p.shape[1]  # indices for a chunk
                self.__call__(repeat_ids_p, kv, update_cache=False)  # get score
                kv.start_idx = kv.end_idx

            kv.start_idx = start_idx_tmp
            assert kv.score[0].shape[-1] == kv.ctx_len
```

The temporary pass can see the original cache. Its own new KVs are sliced away at the end ([model/wrapper.py L133–146](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L133-L146)). The scoring interval advances by the length of the supplied target, independent of instruction length. The final assertion checks that the first layer has a score for every document position.

## Locate the denominator of the attention score

The attention hook first updates the cache and only then calls the scorer ([attention/attn.py L44–54](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/attn.py#L44-L54)). This ordering makes the current repeat keys available. For each original KV head, the scorer collects its query heads into a group and gathers three regions.

[attention/score.py L41–51](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/score.py#L41-L51)

```python
        bsz, num_heads, q_len, head_dim = query_states.shape
        num_kv = key_states.size(1)

        query_states = query_states.view(bsz, num_kv, -1, q_len, head_dim)
        key_states = torch.cat(
            [
                key_states[:, :, :self.sink],  # sink tokens (generally system prompt)
                key_states[:, :, self.start_idx:self.end_idx],  # KV chunk in the cache
                key_states[:, :, -q_len:],  # KV repeat chunk
            ],
            dim=2)
```

The schematic in Figure 7 uses a chunk plus reconstruction input. This implementation also includes the sink positions. Keys elsewhere in the original document do not participate in this auxiliary softmax. The model's own attention forward still has a separate computation ([attention/attn.py L53–79](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/attn.py#L53-L79)). Reducing the size of the scoring matrix therefore does not eliminate the forward pass over the populated cache.

[attention/score.py L57–65](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/score.py#L57-L65)

```python
        attn_weights = torch.matmul(query_states, key_states) / math.sqrt(head_dim)
        self._mask_causal(attn_weights, q_len)

        # bsz, head, group, q, ctx_len
        attn_weights = nn.functional.softmax(attn_weights, dim=-1)  # not fp32
        attn_weights = attn_weights[..., self.sink:self.sink + ctx_len]
        score = attn_weights.amax(dim=(-3, -2))  # max over group, q

        self._update_score(layer_idx, score)
```

The causal mask is added in the final square block corresponding to the new input ([attention/score.py L67–85](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/score.py#L67-L85)). All preceding sink and chunk keys are available. The softmax happens before slicing out the context columns, and the implementation does not explicitly promote it to FP32. A sink key can reduce a context score through the denominator even though it cannot itself be evicted.

[Equation 2, p. 4](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=4) then takes a maximum across grouped query heads and all reconstruction positions. One query assigning probability 0.9 outweighs a position repeatedly receiving 0.3. The maxima need not sum to one. Each layer appends these scores along the original time dimension ([attention/score.py L28–34](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/score.py#L28-L34)).

## Interpret the requested fraction

The evicting cache defaults to pair-level global selection. Only a level containing `uniform` takes the per-head branch.

[attention/kvcache.py L123–130](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/kvcache.py#L123-L130)

```python
    def prune(self, ratio: float, level="pair"):
        """ Prune the KV cache 
        """
        if "uniform" in level:
            self.valid, thres = self._threshold_uniform(self.score, ratio)
        else:
            self.valid, thres = self._threshold(self.score, ratio)
        assert self.valid.size(-1) == self.ctx_len
```

[attention/score.py L91–102](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/score.py#L91-L102)

```python
        if type(score) == list:
            score = torch.stack(score, dim=0)
        if ratio < 1:
            score_sort = torch.sort(score.reshape(-1), descending=True).values
            n = max(int(len(score_sort) * ratio) - 1, 0)
            thres = score_sort[n].item()
            valids = torch.where(score > thres, True, False).bool()
        else:
            valids = torch.ones_like(score, dtype=bool)
            thres = 0.

        return valids, thres
```

For $N$ scored entries and $0<r<1$, set $k=\lfloor Nr\rfloor$. When $k\ge1$ the code picks the $k$th largest score as the threshold and keeps entries **strictly above it**. With ten distinct scores and $r=0.3$ this retains two. Ties at the boundary can only reduce that count. For $k=0$ the first score supplies the threshold, and none survives. At $r=1$ a separate branch keeps everything.

[attention/score.py L108–117](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/score.py#L108-L117)

```python
        for nl, score in enumerate(scores):
            if ratio < 1:
                n_seq = score.size(-1)
                k = int(n_seq * ratio)
                _, topk_indices = torch.topk(score, k, dim=-1)
                valid = torch.zeros_like(score, dtype=bool)
                valid.scatter_(-1, topk_indices, True)
            else:
                valid = torch.ones_like(score, dtype=bool)
            valids.append(valid)
```

The uniform alternative scatters selected indices. Ten positions in one head at 0.3 give three slots even when several scores coincide. Global selection permits uneven head lengths, whereas applying the uniform rule imposes the same count on each head of equal length.

The context-independent variant at [README.md L75–85](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/README.md#L75-L85) bypasses reconstruction. Its loader takes an elementwise maximum across saved head-score files and repeats each score over the context ([model/wrapper.py L40–58](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L40-L58), [model/wrapper.py L245–249](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L245-L249)). Many positions then tie by construction, so the strict cutoff can drop a whole head at once.

## Turn the mask into compact KV storage

[Page 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/f4eaa4b8f2d08edb3f0af990d56134ea-Paper-Conference.pdf#page=6) specifies eviction before KV replication for grouped queries. The realized ratio measures the mask over context pairs, excluding prompt and later queries ([attention/kvcache.py L132–138](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/kvcache.py#L132-L138)). The cache pads this mask with protected regions.

[attention/kvcache.py L143–150](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/kvcache.py#L143-L150)

```python
        valid = torch.cat([self.valid_pad, self.valid[layer_idx]], dim=-1)  # sys prompt + context

        size = list(valid.shape)
        size[-1] = n_seq - valid.shape[-1]
        ones = torch.ones(size, device=valid.device, dtype=bool)
        valid = torch.cat([valid, ones], dim=-1)  # sys prompt + context + query ...

        return valid
```

[attention/kvcache.py L159–171](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/kvcache.py#L159-L171)

```python
        for layer_idx in range(self.n_layers):
            _, _, klen, dim = self.key_cache[layer_idx].shape
            valid = self._get_valid(layer_idx, klen)

            self.key_cache[layer_idx] = self.key_cache[layer_idx].contiguous().view(
                -1, dim)[valid.view(-1)]
            self.value_cache[layer_idx] = self.value_cache[layer_idx].contiguous().view(
                -1, dim)[valid.view(-1)]

            lens_k_head = valid.sum(-1).squeeze().int()  # length of retained KV per head
            cu_seqlens_k = lens_k_head.cumsum(0).int()
            cu_seqlens_k = torch.cat(
                [torch.tensor([0], dtype=torch.int32, device=self.device), cu_seqlens_k])
```

Flattening and boolean indexing apply the same selection to keys and values, preserving temporal order within each head. Cumulative lengths give the boundaries of the resulting ragged segments. At query time the cache reshapes queries by KV head, adds the new sequence length to the offsets and supplies per-head intervals ([attention/kvcache.py L197–213](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/kvcache.py#L197-L213)). The attention call uses the variable-length kernel.

[attention/attn.py L61–73](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/attn.py#L61-L73)

```python
        attn_output = flash_attn_varlen_func(
            query_states,
            key_states,
            value_states,
            cu_seqlens_q=info["cu_len_q"],
            cu_seqlens_k=info["cu_len_k"],
            max_seqlen_q=info["max_len_q"],
            max_seqlen_k=info["max_len_k"],
            dropout_p=dropout_rate,
            causal=True,
        )
        attn_output = attn_output.view(bsz, self.config.num_key_value_heads, q_len,
                                       self.num_key_value_groups, self.head_dim).transpose(1, 2)
```

## Restore the same document for another question

The default generator returns to the previously recorded length after answering. With persistent updates enabled the input history also grows ([model/wrapper.py L252–263](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L252-L263), [model/wrapper.py L271–284](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/model/wrapper.py#L271-L284)). Restoring a compacted cache requires per-head slicing. A single truncation of the flattened tensor would take tokens only from its last segments.

[attention/kvcache.py L86–100](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/kvcache.py#L86-L100)

```python
            if self.info["flatten"]:
                cu_klen = self.info["cu_len_k"][layer_idx]
                head_lens = self.info["len_k"][layer_idx]

                self.key_cache[layer_idx] = torch.cat([
                    self.key_cache[layer_idx][cu_klen[h]:cu_klen[h] + head_lens[h]]
                    for h in range(self.n_heads_kv)
                ])
                self.value_cache[layer_idx] = torch.cat([
                    self.value_cache[layer_idx][cu_klen[h]:cu_klen[h] + head_lens[h]]
                    for h in range(self.n_heads_kv)
                ])

                self.info["cu_len_k"][
                    layer_idx] -= self.info["offset"][layer_idx] * self.info["cu_head"]
```

The routine separately restores the logical token count ([attention/kvcache.py L101–112](https://github.com/snu-mllab/KVzip/blob/5d8472975d286e3da6b52178af39d18904330c0d/attention/kvcache.py#L101-L112)). This is what lets the next independent question reuse the compressed document while excluding the preceding answer. The cutoff examples above are consequences of the index arithmetic. The source trace leaves generated text, memory consumption and CUDA execution unverified.
