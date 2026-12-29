# 171 · Scissorhands: Exploiting the Persistence of Importance Hypothesis for LLM KV Cache Compression at Test Time

[NeurIPS 2023 manuscript](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf) · [Local manuscript text](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf) · [lzcemma/Scissorhands at `d0bf444b7f78127b2052fe8edfd4d386efd33455`](https://github.com/lzcemma/Scissorhands/tree/d0bf444b7f78127b2052fe8edfd4d386efd33455)

Scissorhands uses attention history to decide which earlier positions are worth keeping. Its memory claim depends on two operations that can be tested independently. A score rule can exclude earlier positions from an attention computation. A storage rule must also prevent the corresponding keys and values from occupying the cache. The released OPT example exposes the first operation in detail.

## 1. Specify the paper's storage invariant

**Main body.** [§3.2, pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=4) defines pivotal tokens by a large attention score and studies whether previously pivotal positions remain influential. [Algorithms 1–2, p. 6](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=6) turn this observation into a procedure. Append the current key and value. If the number of retained entries exceeds $B$, count low-attention events over a history window, protect recent entries and remove $m$ entries with large counts from both caches. The returned length has to satisfy $n\le B$.

Algorithm 2 displays a comparison against $1/t$. Its printed slice `I[:-r]` would clear older counters under ordinary Python slicing. The accompanying comment and the discussion on [p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=7) identify the **recent** positions as protected. That prose also describes $m=0.5B$ in the experiment, equal allocation among heads in a layer and more room for later layers. The distinction between a fixed number dropped and a threshold on scores will matter below.

## 2. Trace the OPT-66B command and the meaning of budget

The release instructions ([README.md L18–30](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/README.md#L18-L30)) point to the C4 preparation file and two evaluation launchers. The preparation code shuffles the streaming English validation split with seed 42, accepts documents with at least 1,024 token IDs, and requests echoed text and token log probabilities ([Decentralized_FM_alpha/c4_val/getdata.py L18–39](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/c4_val/getdata.py#L18-L39)). Its output name is `c4_valid_min1024.jsonl`. The sparse launcher names `c4_valid.jsonl` and a machine-specific checkpoint, so both paths need to be resolved ([Decentralized_FM_alpha/run_infer_opt_66b_sparse_c4.sh L1–5](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/run_infer_opt_66b_sparse_c4.sh#L1-L5), [Decentralized_FM_alpha/run_infer_opt_66b_sparse_c4.sh L13–16](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/run_infer_opt_66b_sparse_c4.sh#L13-L16)).

[Decentralized_FM_alpha/run_infer_opt_66b_sparse_c4.sh L7–10](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/run_infer_opt_66b_sparse_c4.sh#L7-L10)

```bash
export LRU_WINDOW=100
export POSITION_WINDOW=10
LRU_WINDOW=100
POSITION_WINDOW=10
```

[Decentralized_FM_alpha/run_infer_opt_66b_sparse_c4.sh L13–26](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/run_infer_opt_66b_sparse_c4.sh#L13-L26)

```bash
ARGS="--model-name /lustre/fsw/nvresearch/ldm/diffusion/checkpoint/opt-66b-new \
--model-type opt_dropkv \
--seed 42 \
--fp16 \
--num-layers 8 \
--max-layers 64 \
--budget 32800 \
--num-iters 2 \
--dist-url tcp://127.0.0.1:9032 \
--token-micro-batch-size 2 \
--world-size 8 --pipeline-group-size 8 --data-group-size 1 \
--pp-mode pipe_sync_sample_mask_token_pipe \
--infer-data ${file} \
--output-path ${output_file}"
```

There are eight pipeline stages with eight layers each. The runner constructs a request processor before selecting the inference pipeline ([Decentralized_FM_alpha/run_infer_opt_66b_sparse_c4.sh L28–45](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/run_infer_opt_66b_sparse_c4.sh#L28-L45), [Decentralized_FM_alpha/dist_inference_runner.py L78–84](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/dist_inference_runner.py#L78-L84)). The number 32,800 is especially easy to misread.

[Decentralized_FM_alpha/task_datasets/inference_data.py L290–304](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/task_datasets/inference_data.py#L290-L304)

```python
                # args.token_micro_batch_size = 2 # TODO: hard code
                args.batch_size = (
                    max(
                        budget
                        // (
                            (args.input_seq_length + args.generate_seq_length)
                            * self.num_completions
                        ),
                        args.token_micro_batch_size,
                    )
                    // args.token_micro_batch_size
                    * args.token_micro_batch_size
                )
                args.batch_size = min(
                    args.batch_size, 64
```

This branch divides the budget by requested sequence length times the number of completions, rounds the batch to a microbatch multiple and caps it at 64. Another branch also uses a length-dependent batch calculation ([Decentralized_FM_alpha/task_datasets/inference_data.py L318–327](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/task_datasets/inference_data.py#L318-L327)). This is a batching control. A bound on per-head KV entries would require a comparison with the number of retained keys inside the cache manager.

[Decentralized_FM_alpha/pipeline_parallel/dist_pp_utils.py L57–58](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/pipeline_parallel/dist_pp_utils.py#L57-L58)

```python
    elif args.pp_mode == 'pipe_sync_sample_mask_token_pipe':
        return DistSampleInferenceMaskTokenPipeSync(args, device, rank=rank, be_coordinated=be_coordinated)
```

The selected class derives from the token-pipeline implementation ([Decentralized_FM_alpha/pipeline_parallel/dist_pp_utils.py L11–11](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/pipeline_parallel/dist_pp_utils.py#L11-L11), [Decentralized_FM_alpha/pipeline_parallel/dist_pipeline_inference_mask_sample_token_pipe_sync.py L8–14](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/pipeline_parallel/dist_pipeline_inference_mask_sample_token_pipe_sync.py#L8-L14)). For `opt_dropkv` the latter imports the modified attention block ([Decentralized_FM_alpha/pipeline_parallel/dist_pipeline_inference_mask_greedy_token_pipe_sync.py L297–308](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/pipeline_parallel/dist_pipeline_inference_mask_greedy_token_pipe_sync.py#L297-L308)). Its layer index is global across ranks, $8\cdot\mathrm{rank}+\mathrm{local\ index}$ ([Decentralized_FM_alpha/pipeline_parallel/dist_pipeline_inference_mask_greedy_token_pipe_sync.py L325–336](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/pipeline_parallel/dist_pipeline_inference_mask_greedy_token_pipe_sync.py#L325-L336)). A failed per-layer state load prints a warning and continues, so confirming successful checkpoint loading would be necessary for a numerical run ([Decentralized_FM_alpha/modules/hf_opt_dropkv.py L438–453](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L438-L453)).

## 3. Find the layers, positions and tensors affected

[Decentralized_FM_alpha/modules/hf_opt_dropkv.py L455–466](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L455-L466)

```python
        module.layer_index = layer_index
        module.self_attn.layer_index = layer_index
        module.self_attn.compress_flag = False
        if layer_index >= 5 and layer_index <= 35:
            module.self_attn.compress_flag = True
            module.self_attn.start_compress_length = 100
            module.self_attn.lru_window = int(os.environ.get("LRU_WINDOW", None))
            module.self_attn.position_window = int(
                os.environ.get("POSITION_WINDOW", None)
            )
            module.self_attn.keep_ratio = []
            module.self_attn.lru_keep_ratio = []
```

Indices 5 through 35 inclusive give 31 enabled blocks. The first affected query has zero-based index 100. The environment variables specify a 100-query history and a ten-position protected suffix. These values do not impose a limit of 100 keys. The remaining layers have the compression flag cleared.

In self-attention, a past tuple causes the new key and value rows to be concatenated along the sequence dimension. Without a past tuple the block simply creates them ([Decentralized_FM_alpha/modules/hf_opt_dropkv.py L240–249](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L240-L249)). The decoder saves the tuple before calculating the score matrix.

[Decentralized_FM_alpha/modules/hf_opt_dropkv.py L259–267](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L259-L267)

```python
            past_key_value = (key_states, value_states)

        proj_shape = (bsz * self.num_heads, -1, self.head_dim)
        query_states = self._shape(query_states, tgt_len, bsz).view(*proj_shape)
        key_states = key_states.view(*proj_shape)
        value_states = value_states.view(*proj_shape)

        src_len = key_states.size(1)
        attn_weights = torch.bmm(query_states, key_states.transpose(1, 2))
```

The attention mask comes from the current inputs and past length ([Decentralized_FM_alpha/modules/hf_opt_dropkv.py L473–498](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L473-L498)). After adding that mask and bounding logits below by the dtype minimum, the code saves a copy of the logits ([Decentralized_FM_alpha/modules/hf_opt_dropkv.py L275–290](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L275-L290)). FP16 scores go through a float32 softmax and are then cast back ([Decentralized_FM_alpha/modules/hf_opt_dropkv.py L292–300](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L292-L300)). The resulting array has one row per batch item, attention head and query.

## 4. Compute a decision for an old key

[Decentralized_FM_alpha/modules/hf_opt_dropkv.py L302–304](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L302-L304)

```python
        if self.compress_flag:  # dropkv during prompting for evaluation purpose
            if tgt_len != 1:
                mean_score = torch.ones_like(attn_weights, device=attn_weights.device)
```

The commented reciprocal-threshold calculation is skipped ([Decentralized_FM_alpha/modules/hf_opt_dropkv.py L306–313](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L306-L313)). The active threshold for each query is an order statistic of its entire source axis of length $S$.

[Decentralized_FM_alpha/modules/hf_opt_dropkv.py L314–325](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L314-L325)

```python
                mean_score = attn_weights.sort().values[
                    :, :, int(0.9 * src_len) : int(0.9 * src_len) + 1
                ]

                # compress start from start_compress_length
                for i in range(self.start_compress_length, src_len, 1):
                    window_start = i - self.lru_window if i - self.lru_window > 0 else 0

                    lru_score = (
                        attn_weights[:, window_start:i, :i]
                        > mean_score[:, window_start:i, :i]
                    ).sum(dim=1)
```

For fixed batch item and head, let $\theta_h$ be the ascending element at zero-based index $\lfloor0.9S\rfloor$ of query row $h$. At query $i$ the hit count for $j<i$ is

$$
c_{ij}=\sum_{h=\max(0,i-100)}^{i-1}\mathbf{1}[A_{hj}>\theta_h].
$$

The sorted axis includes the future positions suppressed by the causal mask. It therefore uses a different reference population from sorting only the visible prefix. At $S=1024$ the selected index is 921, so at most 102 entries can strictly exceed the threshold. If a very early query has at most 102 positive entries and the rest are exact zeros, the threshold is zero and all positive entries count. Ties at a positive cutoff also reduce the number of hits. The code does not compare these rows with the paper's reciprocal threshold.

[Decentralized_FM_alpha/modules/hf_opt_dropkv.py L331–337](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L331-L337)

```python
                    # keep last position_window tokens
                    positon_window = (
                        i - self.position_window if i - self.position_window > 0 else 0
                    )
                    lru_score[:, positon_window:] = (
                        1.0  # keep last position_window tokens
                    )
```

The last ten older positions receive a forced positive count. At $i=100$ this means positions 90 through 99. Among positions 0 through 89, one hit suffices for the current query. A key with one hit and a key with 100 hits are treated identically at this decision. There is no sort of counters to select exactly $m$ victims.

## 5. Trace how the decision changes later queries

[Decentralized_FM_alpha/modules/hf_opt_dropkv.py L343–355](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L343-L355)

```python
                    # mask attention score
                    attn_weights[:, i, :i] = torch.where(
                        lru_score == 0,
                        torch.tensor(
                            torch.finfo(attn_weights.dtype).min,
                            device=attn_weights.device,
                        ).float(),
                        attn_weights_raw[:, i, :i].float(),
                    )
                    attn_weights[:, i, i:] = attn_weights_raw[:, i, i:]
                    attn_weights[:, i, :] = nn.functional.softmax(
                        attn_weights[:, i, :], dim=-1
                    )
```

The update selects the original masked logit for each retained past entry and a very negative value for each rejected one. Positions from the query itself onward recover the original causally masked logits. Softmax now reallocates probability over the surviving support. For original probabilities $(0.2,0.3,0.5)$, suppressing the first coordinate gives $(0,0.375,0.625)$ in exact arithmetic.

There is an order dependency. The thresholds were saved once before the query loop. The hit calculation reads `attn_weights`, whose earlier rows have already been overwritten. A retained probability of 0.3 can become 0.375, crossing a saved threshold of 0.35. Computing all hits once from the initial probabilities would miss this effect. The two recorded keep statistics are taken before and after suffix protection. They count hits across the flattened batch and head axis but divide only by the number of heads and $i+1$ ([Decentralized_FM_alpha/modules/hf_opt_dropkv.py L327–341](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L327-L341)). With multiple examples these values cannot be interpreted directly as per-example retention fractions.

Two input limits follow from the loop. For a multi-token call of source length at most 100, the loop never assigns `lru_score`, but cleanup tries to delete it ([Decentralized_FM_alpha/modules/hf_opt_dropkv.py L357–360](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L357-L360)). The prepared long documents avoid that particular limit for a normal prompt. A call with a nonempty past and multiple new queries can have $S$ larger than the query count. The loop uses the source length to index query rows, so its natural domain is a square prompt matrix.

## 6. Inspect what survives for the next call

[Decentralized_FM_alpha/modules/hf_opt_dropkv.py L387–391](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L387-L391)

```python
        attn_probs = nn.functional.dropout(
            attn_weights, p=self.dropout, training=self.training
        )

        attn_output = torch.bmm(attn_probs, value_states)
```

[Decentralized_FM_alpha/modules/hf_opt_dropkv.py L404–408](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L404-L408)

```python
        attn_output = attn_output.reshape(bsz, tgt_len, self.embed_dim)

        attn_output = self.out_proj(attn_output)

        return attn_output, attn_weights_reshaped, past_key_value
```

The value product consumes the original full value tensor. The saved key/value tuple returns from attention and the decoder returns `present` ([Decentralized_FM_alpha/modules/hf_opt_dropkv.py L494–499](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L494-L499), [Decentralized_FM_alpha/modules/hf_opt_dropkv.py L523–523](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/modules/hf_opt_dropkv.py#L523-L523)). Deleting temporary score arrays does not shorten those tensors. Moreover, a one-token call bypasses the history loop at line 303. The launcher aggregates token log probabilities for perplexity ([Decentralized_FM_alpha/run_infer_opt_66b_sparse_c4.sh L52–64](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/Decentralized_FM_alpha/run_infer_opt_66b_sparse_c4.sh#L52-L64)), which cannot demonstrate a memory bound.

**Release boundary.** The README lists generation and few-shot code as pending ([README.md L32–34](https://github.com/lzcemma/Scissorhands/blob/d0bf444b7f78127b2052fe8edfd4d386efd33455/README.md#L32-L34)). The [four-bit combination on p. 9](https://proceedings.neurips.cc/paper_files/paper/2023/file/a452a7c6c463e4ae8fbdc614c6e983e6-Paper-Conference.pdf#page=9) is a separate experiment. The FP16 prompt path above establishes a masking rule. Physical eviction, bounded cache allocation across generation steps and the four-bit cache representation remain unverified for this source.
