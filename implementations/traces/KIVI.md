# KIVI stores recent keys and values on different schedules

[Implementation guide](../README.md) · [Paper](https://arxiv.org/abs/2402.02750v2) · [Numerical checks](../checks/serving.py)

**Input and result.** Start with an ordinary FP16 Llama checkpoint and a prompt. The model generates text and holds a temporary packed cache in each decoder layer. There is no fitting run, change to the checkpoint, or learned parameter. The key question for a two-bit result is which tokens the current query actually sees at two bits.

Static reading of `jy-yuan/KIVI` at `876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6`. The trace covers the Llama FlashAttention path for a single unpadded prompt and greedy one-token decode. No model, extension or benchmark was run.

## Why two schedules?

Earlier cache compression such as FlexGen already used grouped rounding. The [paper's Table 2 and analysis](https://arxiv.org/abs/2402.02750v2) give a reason to change the axes. On Llama-2-13B, grouping values by channel makes their reconstruction error look better (3.73 versus 4.57), yet the reported error after attention mixes them is 49.89 versus 3.55. A large value in a low-attention token can set the step size for the token that matters. Grouping within each token prevents this particular coupling. Keys have recurring high-magnitude channels, so isolating each channel across time protects other channels.

The clearest implementation detail is the [transpose on keys](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L425-L436) and its [absence on values](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L442-L452). The same last-axis quantizer implements both decisions. One can compress a whole value row as soon as it arrives. A key channel needs several time steps to form its group. KIVI also deliberately retains recent values to limit error. The paper's measurements give no guarantee for an architecture where the outlier channel shifts from token to token.

## From LongBench to the first packed word

1. For the [documented interface](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/README.md#L113-L118), take `bash scripts/long_test.sh 0 2 2 32 128 meta-llama/Llama-2-7b-hf`. The [launcher](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/scripts/long_test.sh#L3-L17) passes the key and value widths, group size G and residual length R explicitly. The [Python defaults](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/utils/process_args.py#L20-L43) are 2, 2, **128**, 128. Using those defaults changes G from the paper's usual 32. The [loader](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/pred_long_bench.py#L104-L151) selects KIVI only if **both** widths are below 16. A 2/16 experiment through this driver would load standard Llama for both sides.
2. The [prompt loop](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/pred_long_bench.py#L48-L84) keeps the ends of overlong prompts, decodes them, optionally adds a chat template, then tokenizes again. Log this final input length. It determines the first flush. The [output path](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/pred_long_bench.py#L204-L221) includes the K width but omits the V width and opens each JSONL for writing. A V-only sweep needs separate directories to preserve results.
3. The driver sets `use_flash=True`. The [decoder selector](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L564-L572) chooses `LlamaFlashAttention_KIVI`. [Projections and RoPE](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L298-L315) create queries with Hq heads and keys and values with Hkv heads, each of width D. Keys are rotated before caching. On prefill, [FlashAttention](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L401-L424) sees full precision K and V before compression. A prompt followed by just one predicted token therefore poorly tests cache error.
4. For T stored positions let Kp = T − (T mod R) and Vp = max(T − R, 0). [The nine returned fields](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L425-L455) are key codes, key tail, key scale, key minimum, the same four value fields and T. Empty prefixes can be `None`. [Generation](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L908-L932) uses T to remove the consumed prefix.

For b-bit codes let P = 32/b. Omit the common leading dimensions [batch, Hkv]. These sizes assume aligned groups and complete words.

| Cache | int32 words | Each FP16 scale or minimum | FP16 tail |
|---|---|---|---|
| K | [D, Kp/P] | [D, Kp/G] | [T − Kp, D] |
| V | [Vp, D/P] | [Vp, D/G] | [T − Vp, D] |

[The packer](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/new_pack.py#L217-L252) forms groups, reduces min m and max M, computes s = (M − m)/(2ᵇ − 1), then rounds clipped (x − m)/s. [Bit shifts](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/new_pack.py#L141-L154) place code i at offset ib. For b = 2 and a group spanning [−1, 2], the first four entries −1, 0, 1, 2 yield bytes starting with `0xe4` (0 + 4 + 32 + 192). A zero-width range reaches division by zero without an explicit guard. Check finite intermediate values separately from final reconstructed values.

## What token 128 sees

Consider a 127-token prompt, D = 128, R = 128, G = 32 and b = 2. Every packed scalar costs 2 + 32/32 = 3 bits including the two FP16 metadata entries per group. A packed row costs 48 bytes and a full row 256 bytes. These counts cover tensor payload per KV head per layer, excluding temporary allocations.

| Positions processed | Packed K / FP16 K | Packed V / FP16 V | Bytes after return |
|---|---|---|---:|
| 127 | 0 / 127 | 0 / 127 | 65,024 |
| 128 | 128 / 0 | 0 / 128 | 38,912 |
| 129 | 128 / 1 | 1 / 128 | 39,216 |

When processing token 128, [the decoder](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L323-L356) computes all 128 logits with full keys and only then packs them. At token 129 the first 128 keys contribute via CUDA, the last via a dense product. Their logits share one scaled, masked [FP32 softmax](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L358-L385) whose result is cast back. All 129 values still enter this output at full precision. [The oldest value is packed afterwards](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L386-L399). In contrast, [Algorithm 1, p. 12](https://arxiv.org/pdf/2402.02750v2#page=12) evicts before attention. Matching stored bytes alone will miss the discrepancy.

[The CUDA wrapper](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/matmul.py#L198-L219) transposes packed codes and metadata into contiguous buffers for both products. [The two-bit kernel](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/csrc/gemv_cuda.cu#L348-L385) maps query heads to shared KV heads. It [unpacks, evaluates s·code + m and reduces in float](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/csrc/gemv_cuda.cu#L401-L425) before writing half precision. Contiguous copies and repeated concatenation can raise peak memory above the table.

## Tests and compute

**My proposed checks.** On identical teacher-forced tokens, compare the release with an explicit dequantization reference, then change only eviction order to match Algorithm 1. Inspect pre-softmax logits at 128 and the value product at 129, alongside an FP16 control. A difference only after eviction order changes implicates timing. A disagreement with the same-order reference calls for a kernel or layout check first. Also test short prompts with Hq = 32 and Hkv = 8. The [all-full value branch](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L377-L384) omits `repeat_kv`, leaving incompatible head counts in ordinary batched matmul. Multi-token cached decode also needs independent verification. [The launch](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/quant/csrc/gemv_cuda.cu#L521-L555) uses a third grid dimension for query rows but the two-bit kernel addresses by batch and packed output only.

**Compute.** One 80 GB A100 matches the paper's [Llama-2-7B throughput setup](https://arxiv.org/abs/2402.02750v2) and permits a smaller single-request check. There is no separate PTQ job. [The timing example](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/mem_spd_test.py#L8-L31) omits the `use_flash` flag required by the [constructor](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/models/llama_kivi.py#L22-L38) unless the loaded config supplies it. It [times three generations](https://github.com/jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6/mem_spd_test.py#L51-L71) with a repeated synthetic prompt, batch 96 and at most 338 output tokens. Recovering the reported 2.35–3.47× throughput would require the ShareGPT-derived workload, FP16 comparison and capacity sweep. Full reproduction also spans multiple models, tasks and residual settings. Neither wall time nor campaign GPU-hours follows from that ratio.

[Compare implementations](../cache.md) · [Check the arithmetic](../checks/serving.py)
