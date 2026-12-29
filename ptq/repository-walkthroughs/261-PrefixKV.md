# 261 · PrefixKV: Adaptive Prefix KV Cache is What Vision Instruction-Following Models Need for Efficient Generation

[NeurIPS 2025 manuscript](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf) · [Local manuscript text](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf) · [THU-MIG/PrefixKV at `597f1ab032704951550f93bcc8a23f1454b80aa4`](https://github.com/THU-MIG/PrefixKV/tree/597f1ab032704951550f93bcc8a23f1454b80aa4)

## Distinguish an importance prefix from a prompt prefix

[Section 3, pp. 3–4](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf#page=3) seeks to keep the most useful KV entries under one budget shared by all layers of a vision-language model. The prefix is taken after ranking by importance. A retained image patch or text token can be anywhere in the original sequence. This method changes the number of stored entries while preserving the selected vectors' numerical representation.

The LLaVA-7B invocation at [README.md L52–61](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/README.md#L52-L61) supplies `--method prefixkv` and `--ratio 0.5`. This matters because the parser defaults to a different method and ratio. The runner also overrides the constructor's four initial positions with one.

[eval_ppl.py L226–232](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/eval_ppl.py#L226-L232)

```python
    parser.add_argument("--start-size", type=int, default=1)
    parser.add_argument("--recent-size", type=int, default=2047)
    parser.add_argument("--eval-samples", type=int, default=100)
    parser.add_argument("--exp-name", type=str, default="llava-7b")
    parser.add_argument("--method", type=str, default="elastic")
    parser.add_argument("--ratio", type=float, default=0.2)
    parser.add_argument("--profile", action="store_true", default=False)
```

[eval_ppl.py L102–112](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/eval_ppl.py#L102-L112)

```python
            if args.method == "prefixkv":
                kv_cache = PrefixKV(
                    model_name=model_name,
                    start_size=args.start_size,
                    recent_size=args.recent_size,
                    k_seq_dim=k_seq_dim,
                    v_seq_dim=v_seq_dim,
                    ratio=args.ratio,
                    layer_num=32 if "7b" in model_name else 40,
                    profile=args.profile,
                )
```

The driver installs an attention patch ([eval_ppl.py L40–48](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/eval_ppl.py#L40-L48)), allocates 32 layers for this model, and requests attention matrices for both prompt and continuation ([eval_ppl.py L147–172](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/eval_ppl.py#L147-L172), [eval_ppl.py L175–193](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/eval_ppl.py#L175-L193)). It maintains a running count from the logits independently of how many entries remain in each layer. The patch indexes rotary embeddings using the supplied positions, rotates the current keys and concatenates earlier keys and values ([patch_attention_forward.py L42–52](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/patch_attention_forward.py#L42-L52)). This placement preserves the rotary phase of an already stored key during a gather.

## Measure how much attention each position receives

The attention patch normalizes the scores before returning them ([patch_attention_forward.py L60–78](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/patch_attention_forward.py#L60-L78)). For prefill the cache computes $I_j=H^{-1}\sum_h\sum_i A_{hij}$, the attention received by key $j$ over all query positions $i$ and heads $h$. The release averages over heads before summing queries. Exchanging the two linear reductions leaves the definition on [p. 3](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf#page=3) unchanged in exact arithmetic.

[prefixkv.py L89–100](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/prefixkv.py#L89-L100)

```python
    def __call__(self, past_key_values, num_of_token=None, attentions=None):
        if past_key_values is None:
            return None
        attn_score = [attention.mean(dim=1) for attention in attentions]
        seq_lens = np.array([p[0].size(self.k_seq_dim) for p in past_key_values])

        if attn_score[0].shape[-2] > 1:
            attn_score = torch.stack(attn_score).float()
            self.score_sum = attn_score.sum(dim=-2)
            flag = True
        else:
            flag = False
```

The test uses query length. A one-query call follows decode even if it arrives at the start of a sequence. A multi-query call requires the physical lengths of all layers to equal the logical token count ([prefixkv.py L102–105](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/prefixkv.py#L102-L105)). That condition fits the initial uncompressed prompt and precludes silently treating a chunk appended to uneven caches as fresh prefill.

## Search for a common retained mass

[Section 3.3, Eq. 1 and Algorithm 1, p. 5](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf#page=5) set one cumulative importance target $p$. Let $F_l(k)$ be the normalized mass of the top $k$ positions in layer $l$. The smallest $k$ with $F_l(k)\ge p$ depends on how concentrated that layer is. For priorities $(0.8,0.1,0.1)$ and $(0.4,0.3,0.3)$, a target of 0.7 needs one entry in the first and two in the second.

The profiling helper constructs these descending curves for each layer ([prefixkv.py L20–29](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/prefixkv.py#L20-L29)). The binary search translates the retained length into a **removal count**.

[prefixkv.py L34–41](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/prefixkv.py#L34-L41)

```python
    while(left < right):
        mid = (left + right) / 2.0
        index = torch.searchsorted(all_sorted_scores, torch.full((all_sorted_scores.size(0),1), mid, device=all_sorted_scores.device), right=False)
        count = all_sorted_scores.shape[-1] - (index.squeeze(-1) + 1)
        count = count - protect
        
        count[count < 0] = 0
        count = count.sum()
```

[prefixkv.py L42–47](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/prefixkv.py#L42-L47)

```python
        if abs(count - target_num) < 5:
            break
        elif count < target_num:
            right = mid
        else:
            left = mid
```

The first crossing uses left insertion and adds one to convert a zero-based index to a length. For prompt length $N$ and protection count $P$, the provisional removals are $\max(0,N-k-P)$. All positions participated in the curve, including those later protected. Subtracting $P$ is a conservative allowance that can count protection even when those positions were already among the top entries.

The CLI ratio multiplies the total number of entries to set the number to **remove**. The main-body $R_l$ describes what remains. The symmetric 0.5 example obscures this distinction. When removals are too small the search lowers the mass threshold. It accepts an absolute gap below five entries and has no iteration cap or stalled-midpoint check. A discrete jump can skip that tolerance, leaving a possible nonterminating search.

## Separate calibration from a normal invocation

The offline command adds `--profile` ([README.md L116–127](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/README.md#L116-L127)). Only batch element zero supplies the curves. The release rescales the candidate counts to the target total, truncates to integers, then writes per-layer fractions.

[prefixkv.py L106–115](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/prefixkv.py#L106-L115)

```python
            if self.profile:
                target_num = (seq_lens.sum() * (self.ratio))
                forget_nums = obtain_cdf_num(self.score_sum[:, 0, :attn_score.shape[-1]], target_num, self.start_size+self.protect_size)
                assert(forget_nums.sum() >= 0)
                if forget_nums.sum() != 0: 
                    forget_nums = forget_nums * target_num / forget_nums.sum()
                else:
                    assert(target_num == 0)
                forget_nums = forget_nums.astype(np.int32)
                self.ratios = forget_nums / seq_lens
```

[prefixkv.py L116–122](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/prefixkv.py#L116-L122)

```python
                with open(f'samples/prefixkv_{self.model_name}_{str(self.ratio)}.jsonl', 'a') as f:
                    f.write(json.dumps([f / attn_score.shape[-1] for f in forget_nums.tolist()]) + '\n')
                    f.flush()
            else:
                with open(f'confs/prefixkv_{self.model_name}_{str(self.ratio)}.json', 'r') as f:
                    self.ratios = np.array(json.load(f))
                forget_nums = (self.ratios * seq_lens).round().astype(np.int32)
```

The saved observations go to a JSONL file under `samples`. The normal path loads a model- and ratio-specific JSON array under `confs` and rounds products to the nearest integer. [Section 4, p. 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf#page=6) describes offline estimation from ten samples. The shown profiling call appends one observation. It does not itself aggregate those observations into the shipped file.

The released 7B file at [confs/prefixkv_llava-v1.5-7b_0.5.json L1–1](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/confs/prefixkv_llava-v1.5-7b_0.5.json#L1-L1) has 32 removal fractions ranging from 0.114339 to 0.764576, averaging 0.499051. Applying the ordinary rounding rule to a hypothetical 1,000 positions per layer removes 15,972 of 32,000 entries. The resulting 16,028 retained positions illustrate why the requested global fraction need not be exact.

## Gather a different chronological subsequence in each layer

Regardless of how the counts were obtained, each example gets its own ranking. The eligible interval excludes the first configured positions and the final position. Ascending sort followed by dropping the first entries implements the descending-prefix rule on that interval.

[prefixkv.py L132–142](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/prefixkv.py#L132-L142)

```python
                for idx in range(self.layer_num):
                    forget_num = forget_nums[idx]
                    assert(forget_num >= 0)
                    seq_len = seq_lens[idx]
                    selected_idx = torch.argsort(self.score_sum[idx, :, self.start_size:(seq_len - self.protect_size)])[:, forget_num:] + self.start_size
                    selected_idx = selected_idx.sort().values

                    device = selected_idx.device
                    pre = torch.arange(self.start_size, device=device).unsqueeze(0).expand(self.batch_size, -1)
                    post = torch.tensor([seq_len - self.protect_size], device=device).unsqueeze(0).expand(self.batch_size, -1)
                    selected_idx = torch.cat([pre, selected_idx, post], dim=-1) # the last token is always kept
```

Sorting the selected **indices** again restores time order. The two gathers extend each example's index list over all heads and coordinates.

[prefixkv.py L153–159](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/prefixkv.py#L153-L159)

```python
                    k, v = past_key_values[idx]
                    selected_idx = selected_idx.to(k.device)

                    k_select = k.gather(dim=-2, index=selected_idx.view(self.batch_size,1,-1,1).expand(-1, k.shape[1], -1 ,k.shape[-1]))
                    v_select = v.gather(dim=-2, index=selected_idx.view(self.batch_size,1,-1,1).expand(-1, v.shape[1], -1 ,v.shape[-1]))

                    past_key_values_return.append([k_select, v_select])
```

Consequently every head in one layer of one example sees the same surviving tokens. Two layers can retain the same length and still keep different image or text positions.

## Delete at a stored index during decoding

[Page 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/87b8bc2289d95bda4a8b620fc2232a9b-Paper-Conference.pdf#page=6) describes pruning at a fixed distance while maintaining layer-wise ratios. The constructor sets the distance to $-25$ and the final protection size to one ([prefixkv.py L55–79](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/prefixkv.py#L55-L79)). During prefill the negative distance is added to the retained length. A nonpositive result falls back to a middle position.

[prefixkv.py L144–151](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/prefixkv.py#L144-L151)

```python
                    if self.distance > 0:
                        self.selected_idxs.append(self.distance)
                    else:
                        self.selected_idxs.append(seq_len - forget_num + self.distance)
                        if not self.selected_idxs[-1] >= 1:
                            assert(selected_idx.shape[-1] >= 3)
                            self.selected_idxs[-1] = (selected_idx.shape[-1] // 2)
                            assert(self.selected_idxs[-1] >= 1 and self.selected_idxs[-1] <= selected_idx.shape[-1]-2)
```

The stored integer is subsequently reused. The routine decides whether a deletion is due by comparing the actual layer length to the growing logical count times the desired retained fraction.

[prefixkv.py L123–127](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/prefixkv.py#L123-L127)

```python
        else:
            forget_nums = (seq_lens - num_of_token * (1 - self.ratios)).astype(np.int32)
            forget_nums[forget_nums < 0] = 0
        if np.all(forget_nums <= 0):
            return past_key_values
```

[prefixkv.py L164–174](https://github.com/THU-MIG/PrefixKV/blob/597f1ab032704951550f93bcc8a23f1454b80aa4/prefixkv.py#L164-L174)

```python
                for i, (k,v) in enumerate(past_key_values):
                    if forget_nums[i] == 0:
                        past_key_values_return.append([k, v])
                        continue
                    seq_len = seq_lens[i]
                    selected_idx = self.selected_idxs[i]
                    past_key_values_return.append([torch.cat([self.k_slice(k, 0, selected_idx), self.k_slice(k, (selected_idx+1), seq_len),],
                                dim=self.k_seq_dim,),
                            torch.cat([self.v_slice(v, 0, selected_idx), self.v_slice(v, (selected_idx+1), seq_len),],
                                dim=self.v_seq_dim,)])
                return past_key_values_return
```

An affected layer loses exactly one entry at that stored index, even if the computed excess is larger. The index is fixed in the compacted list. As the length grows it need not stay 25 positions from the end. The runner's `recent_size=2047` does not reserve a 2,047-token suffix in either selection rule. The file counts above are independent arithmetic on the saved configuration. The calibration data, provenance of the aggregated ratios and execution of the vision model remain unverified.
