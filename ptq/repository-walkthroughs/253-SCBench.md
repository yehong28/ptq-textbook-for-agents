# SCBench | Which tokens survive from one question to the next?

**Yucheng Li, Huiqiang Jiang, Qianhui Wu, Xufang Luo, Surin Ahn, Chengruidong Zhang, Amir H. Abdi, Dongsheng Li, Jianfeng Gao, Yuqing Yang and Lili Qiu.** *SCBench: A KV Cache-Centric Analysis of Long-Context Methods*, ICLR 2025. [Paper](https://openreview.net/pdf?id=gkUyYcY1W9) · [Local manuscript text](https://openreview.net/pdf?id=gkUyYcY1W9)

**Release.** [microsoft/MInference at `eaa226e211caf3ae2d523e5abc3805b354b2770f`](https://github.com/microsoft/MInference/tree/eaa226e211caf3ae2d523e5abc3805b354b2770f) is checked out at `ptq/codebases/git-clones/microsoft/MInference/eaa226e211caf3ae2d523e5abc3805b354b2770f`. This trace follows the Retr.KV task through both sharing modes with KIVI compression. The separate Tri-shape branch illustrates how a change to cache generation affects what can be reused.

## 1. Choose the stage and the session

**Main body.** [§2 and Figure 5, p. 5](https://openreview.net/pdf?id=gkUyYcY1W9#page=5) distinguish generating entries, compressing stored entries, retrieving reusable blocks and loading selected blocks for attention. [§3.1, Tables 2–3, pp. 6–7](https://openreview.net/pdf?id=gkUyYcY1W9#page=6) group twelve tasks into string retrieval, semantic retrieval, global processing and multitasking. Retr.KV asks for values from a shared collection of key–value pairs. These application keys are text in the prompt. Attention keys are vectors generated from the prompt.

[scbench/scripts/run_all_tasks.sh, L6–L10](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/scripts/run_all_tasks.sh#L6-L10) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```bash
    "vllm;dense" # FullAttention
    "vllm_minference;dense" "vllm_a_shape;dense" "vllm_tri_shape;dense" # 1) KV Cache Generation Stage
    "dense;streamingllm" "dense;snapkv" "dense;pyramidkv" "dense;kivi" # 2) KV Cache Compression Stage
    "vllm_blend;dense" # 3) KV Cache Retrieval Stage
    "dense;quest" "dense;retr_attn" # 4) KV Cache Loading Stage
```

The [launcher loops over methods and tasks](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/scripts/run_all_tasks.sh#L20-L35), turns on chat formatting and sets a 131,072-token limit. Each pair selects attention and cache handling independently. [The third argument `scdq` enables multi-request mode](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/scripts/run_all_tasks.sh#L13-L18). [Golden context is enabled unless explicitly disabled](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/args.py#L65-L69).

[scbench/run_scbench.py, L335–L338](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/run_scbench.py#L335-L338) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```python
        output_path = (
            result_dir / f"prediction_{data_name}{use_scdq}{use_llmlingua}.jsonl"
        )
        examples = load_dataset("microsoft/SCBench", data_name, split="test")
```

[Limits on turns or examples apply after loading](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/run_scbench.py#L348-L358). [The output allowance is task-dependent](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L43-L57), including 150 tokens for Retr.KV. The session budget uses the turn count of the first example, with a special calculation for alternating tasks.

[scbench/run_scbench.py, L391–L394](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/run_scbench.py#L391-L394) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```python
            else:
                max_input_length = max_seq_length - max_new_tokens * max_turn_size
            if scdq_mode:
                max_input_length -= 1000
```

[Only the first formatted segment is truncated](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/run_scbench.py#L116-L129). [Middle truncation retains equal ends](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/run_scbench.py#L59-L79). Thus the method may see different retained text in the two modes even before sharing differs.

## 2. Decide when the first question enters the cache

**Main body.** [§3.2, p. 8](https://openreview.net/pdf?id=gkUyYcY1W9#page=8) specifies gold answers between turns and a shared context independent of later requests. [The dispatch](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/run_scbench.py#L98-L115) builds different input lists.

[scbench/eval_utils.py, L400–L402](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L400-L402) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```python
        context = eg["context"] if "context" in eg else eg["input"]
        context_prompt = template.format(context=context)
        query_prompts = [turn["input"] for turn in eg["multi_turns"]]
```

For multi-request, the [Retr.KV context template omits the question](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L80-L83). [A delimiter separates chat-template prefix and suffix](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L404-L426). On the Transformers path [the first element is encoded and cached once](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L1281-L1299). The [test loop](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L1212-L1234) then decodes each query privately.

[scbench/eval_utils.py, L1222–L1227](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L1222-L1227) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```python
                    result = self._decode(
                        input_ids,
                        max_length=max_length_per_turn,
                        dense_prefix=True,
                        update_global_past_kv=False,
                    )
```

For multi-turn the [first template includes the first question](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L681-L688). Later user messages are preceded by the previous reference answer in the [chat construction](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L707-L733).

[scbench/eval_utils.py, L714–L717](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L714-L717) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```python
                            {
                                "role": "assistant",
                                "content": str(eg["multi_turns"][i - 1]["answer"]),
                            }
```

[Follow-ups request dense prefix processing](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L1256-L1274). In the KIVI wrapper this means [feeding the follow-up one token at a time](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L1414-L1437), with global updates permitted for those known tokens. Generated continuations use [temporary updates under golden context](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L1439-L1450). The next turn receives the reference answer even when the model just predicted something else.

## 3. Follow the compression branch into stored state

**Main body.** [§2, p. 5](https://openreview.net/pdf?id=gkUyYcY1W9#page=5) places KIVI after generation. [§4, p. 8](https://openreview.net/pdf?id=gkUyYcY1W9#page=8) describes greedy BF16 inference. The [dense attention route passes the cache choice to MInference](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/run_scbench.py#L219-L230) and [loads FlashAttention-2 with automatic dtype and device placement](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/run_scbench.py#L243-L260). The actual checkpoint influences the loaded dtype. [Dense attention still invokes the patch](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/models_patch.py#L130-L131).

[minference/models_patch.py, L60–L63](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/models_patch.py#L60-L63) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```python
        if self.config.kv_type == "kivi":
            self.config.attn_kwargs.setdefault("bits", 2)
            self.config.attn_kwargs.setdefault("group_size", 32)
            self.config.attn_kwargs.setdefault("residual_length", 32)
```

[KiviCache reads these defaults](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L560-L575). [First use of a layer partitions K into complete windows and a remainder](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L590-L608). The transposition below places positions along the quantizer's last axis.

[minference/modules/kivi.py, L614–L618](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L614-L618) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```python
                ) = triton_quantize_and_pack_along_last_dim(
                    key_states_quant.transpose(2, 3).contiguous(),
                    self.group_size,
                    self.k_bits,
                )
```

[V keeps the last 32 tokens dense and quantizes earlier positions across head coordinates](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L624-L642). For a 96-token prompt, K can therefore have 96 coded positions while V has 64. Both share the same [last-axis grouping and reduction](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L214-L241).

[minference/modules/kivi.py, L245–L250](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L245-L250) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```python
    scale = (mx - mn) / (2**bit - 1)
    data = data - mn.unsqueeze(-1)
    data.div_(scale.unsqueeze(-1))
    data = data.clamp_(0, 2**bit - 1).round_().to(torch.int32)
    data = data.view(-1, T)
    feat_per_int = 32 // bit
```

[The cache stores two packed prefixes, their steps and minima, and two dense tails](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L644-L659). It returns full repeated K and V for the initial [FlashAttention call](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/forward.py#L135-L166). Prefill can therefore compute with uncompressed tensors while future queries read quantized history.

## 4. Separate temporary history from persistent history

[The decoding class selected for KIVI](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/run_scbench.py#L255-L260) propagates [a global-update switch through all attention layers](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L1375-L1385). The [attention wrapper forwards that switch to the cache](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/forward.py#L91-L100).

[minference/modules/kivi.py, L673–L676](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L673-L676) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```python
            if not update_global_past_kv:
                if len(self.temp_key_cache) == layer_idx:
                    self.temp_key_cache.append(key_states)
                    self.temp_value_cache.append(value_states)
```

[Subsequent temporary entries concatenate with the dense suffix for the current read](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L677-L693). [Global updates extend the stored dense tails](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L694-L725). This active update branch carries forward the original packed tensors. The [separate legacy routine](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L729-L745) cannot be used to infer periodic recompression on this path.

[The decode registry selects KIVI](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/forward.py#L244-L256). [Key and value metadata are cast to FP16](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L961-L980) before [the packed QK multiplication](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L982-L1004). That code expects packed metadata to exist, a constraint for very short prompts. The [external GEMV extension](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L545-L556) is also required.

[minference/modules/kivi.py, L1012–L1015](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L1012-L1015) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```python
    if att_qkquant is not None:
        attn_weights = torch.cat(
            [att_qkquant.to(query_states.dtype), att_qkfull], dim=-1
        ) / math.sqrt(head_dim)
```

[FP32 softmax spans both parts](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L1019-L1033) and [the V multiplication splits weights by V's own tail length](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L1035-L1048). [Greedy argmax and EOS handling](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L1452-L1459) finish a response.

[scbench/eval_utils.py, L1461–L1465](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L1461-L1465) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```python
        if not update_global_past_kv or not disable_golden_context:
            self.global_kv_update_mode(True)
            past_key_values.clear_temp_kv_cache()

        self.past_kv = past_key_values
```

[Cleanup subtracts the temporary length and clears both temporary lists](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/kivi.py#L945-L951). A request therefore discards both its question and generated history, whereas multi-turn preserves its supplied questions and gold continuations. [The wrapper can also carry an EOS flag to the next text segment](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L1467-L1469), which [changes tokenization after a length-limited response](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L1176-L1183).

## 5. Locate Tri-shape on the generation branch

**Main body.** [Figure 5, p. 5](https://openreview.net/pdf?id=gkUyYcY1W9#page=5) extends sink and local attention with a final region of dense causal queries. The launcher's [vLLM route enables prefix caching except for Jamba](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/run_scbench.py#L198-L218), and [the patch supplies 128 initial and 3,968 local positions](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/models_patch.py#L192-L201).

[minference/modules/minference_forward.py, L822–L825](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/minference_forward.py#L822-L825) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```python
    def tri_shape_kernel(q, k, v, n_init, n_local, n_last=100):
        q1, q2 = q[:,:,:-n_last], q[:,:,-n_last:]
        y1 = streaming_forward(q1, k[:,:,:-n_last], v[:,:,:-n_last], n_init, n_local)
        qk = torch.einsum(f'bhmk, bhnk -> bhmn', q2, k) / math.sqrt(q2.shape[-1])
```

[The last 100 queries see all earlier keys with a triangular mask over their own window](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/minference_forward.py#L826-L831). [One-token queries enter the dense branch first](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/minference/modules/minference_forward.py#L841-L849). In multi-request mode [the vLLM wrapper submits prefix plus current query on each call](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/eval_utils.py#L1076-L1099). Physical reuse depends on the engine's prefix cache. This differs from explicitly passing a Transformers cache object.

## 6. Read the score at the correct unit

[Each prediction row carries a session ID, turn, answer and reference](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/run_scbench.py#L409-L433). [Existing IDs are loaded and skipped on resume](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/run_scbench.py#L368-L383). This restores predictions only. [Task mapping](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/compute_scores.py#L417-L425) and [metric dispatch](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/compute_scores.py#L340-L345) lead to this condition.

[scbench/compute_scores.py, L153–L153](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/compute_scores.py#L153-L153) · commit `eaa226e211caf3ae2d523e5abc3805b354b2770f`

```python
    return label in pred
```

Retr.KV counts substring containment, so extra text can pass. [Multi-request averages the prediction rows together](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/compute_scores.py#L512-L518). Multi-turn [groups rows by turn index](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/compute_scores.py#L548-L555) and [computes each turn's mean separately](https://github.com/microsoft/MInference/blob/eaa226e211caf3ae2d523e5abc3805b354b2770f/scbench/compute_scores.py#L617-L624).

**Evidence boundary.** This reading follows the benchmark's two protocols, one compression method and the proposed sparse pattern. It does not verify the other backends, the external GEMV implementation, the dataset contents or actual prefix hits. No model or scorer was executed.
