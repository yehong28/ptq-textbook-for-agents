# Not All Bits Are Equal | Which memory budget does a reasoning run actually use?

**Junhyuck Kim et al.** *Not All Bits Are Equal: Scale-Dependent Memory Optimization Strategies for Reasoning Models*, ICLR 2026. [Conference manuscript](https://openreview.net/pdf?id=b6qQmQ2F13#page=1) · [Local manuscript text](https://openreview.net/pdf?id=b6qQmQ2F13) · [Pinned source tree](https://github.com/krafton-ai/not-all-bits-are-equal/tree/1c01319ad4d4069c8c0704ad965f25e079c4926f). The local checkout is `ptq/codebases/git-clones/krafton-ai/not-all-bits-are-equal/HEAD`.

[§3, p. 4](https://openreview.net/pdf?id=b6qQmQ2F13#page=4) defines effective model size as weight storage. A separate term pays for the key and value cache of each simultaneous trajectory. The distinction makes three counts important. T controls the length of a trajectory, G counts trajectories in a voting group and the number of sampled completions determines the pool available for evaluation. The release can estimate the cost of G simultaneous trajectories from responses collected under a different batching policy.

## Which checkpoint enters the sweep?

[§2, p. 3](https://openreview.net/pdf?id=b6qQmQ2F13#page=3) and [§4, p. 5](https://openreview.net/pdf?id=b6qQmQ2F13#page=5) use GPTQ for four- and eight-bit weights. The README points to precomputed checkpoints and gives a command for quantizing Qwen3-4B ([README.md, L44–L54](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/README.md#L44-L54)). The CLI passes its options into `ModelQuantizer` ([skythought/evals/cli.py, L765–L774](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cli.py#L765-L774)).

[skythought/evals/cli.py, L755–L758](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cli.py#L755-L758)

```python
    bits: int = typer.Option(4, help="Number of bits"),
    group_size: int = typer.Option(64, help="Group size"),
    batch_size: int = typer.Option(2, help="Calibration batch (GPTQ only)"),
    num_samples: int = typer.Option(1024, help="Calibration samples (GPTQ only)"),
```

The constructor on its own defaults to groups of 128 ([skythought/evals/models/quantize.py, L51–L68](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/models/quantize.py#L51-L68)). This matches the setting in [Appendix B, p. 16](https://openreview.net/pdf?id=b6qQmQ2F13#page=16), which describes symmetric weight quantization with FP16 scales and native embeddings, normalization and output head. The CLI supplies 64 unless overridden. The loader selects the first requested texts from a specific English C4 shard ([skythought/evals/models/quantize.py, L90–L97](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/models/quantize.py#L90-L97)). The model wrapper delegates the layerwise GPTQ calculation.

[skythought/evals/models/quantize.py, L114–L122](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/models/quantize.py#L114-L122)

```python
    def _quantize_gptq(self, output_dir: Path, batch_size: int) -> None:
        quant_config = QuantizeConfig(bits=self.bits, group_size=self.group_size)

        logger.info(f"Loading model {self.model_id} for GPTQ quantization")
        model = GPTQModel.load(self.model_id, quant_config)

        calib = self._load_calibration_data()
        logger.info(f"Starting {self.bits}-bit GPTQ quantization")
        model.quantize(calib, batch_size=batch_size)
```

The relevant import is commented out at [skythought/evals/models/quantize.py, L31–L33](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/models/quantize.py#L31-L33). Neither `QuantizeConfig` nor `GPTQModel` is otherwise bound in this module. The direct GPTQ command would encounter an unresolved name before calibration as written. This does not prevent tracing inference from an already quantized checkpoint. The source also cannot establish the group size of an external checkpoint from its name.

## How one trace yields several budgets

The paper describes a continuation cue at early termination and a final-answer prompt at each target from 2,000 to 30,000 tokens ([§3, inference details, p. 4](https://openreview.net/pdf?id=b6qQmQ2F13#page=4)). The repository implements this twice.

**Full cache.** The vLLM example sets a 32,000-token minimum and requests 32 samples at temperature 0.6 ([README.md, L73–L82](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/README.md#L73-L82)). The inference dispatcher enters the continuation loop when a minimum is supplied ([skythought/evals/inference_and_check.py, L540–L552](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L540-L552)). Short completions are selected for another pass.

[skythought/evals/inference_and_check.py, L208–L216](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L208-L216)

```python
        for response in responses:
            for output in response.outputs:
                if len(output.token_ids) < min_tokens:
                    need_continuation.append(output)
                    if output.token_ids and output.token_ids[-1] == im_end_id:
                        output.token_ids = list(output.token_ids[:-1])
                        output.token_ids.extend(continuation_token_ids)
                    new_prompt_ids = list(response.prompt_token_ids) + list(output.token_ids)
                    continuation_prompt_token_ids.append(new_prompt_ids)
```

The token replacement tests for a specific chat terminator. The subsequent text concatenation adds the continuation string while the ID list extends with the new generation ([skythought/evals/inference_and_check.py, L222–L234](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L222-L234)). The truncation command later works from saved text. It tokenizes that text again, cuts the requested prefix, appends the separator and rebuilds the assistant turn ([README.md, L88–L96](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/README.md#L88-L96), [skythought/evals/inference_and_check.py, L1370–L1394](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L1370-L1394)). Several budgets can therefore share the same sampled reasoning prefix.

**Compressed cache.** The Transformers examples pass budgets directly to `evaluate` ([README.md, L108–L121](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/README.md#L108-L121), [README.md, L124–L135](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/README.md#L124-L135)). The dispatcher applies any architecture patch before loading model weights ([skythought/evals/inference_and_check.py, L591–L598](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L591-L598)). It extracts the final-answer cue, a ten-token answer cap, the continuation string and sampling controls ([skythought/evals/inference_and_check.py, L627–L634](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L627-L634)). The manual loop prefills the prompt into a cache, records the final prompt token as its generation seed and encodes only the last token ID of the continuation string ([skythought/evals/inference_and_check.py, L393–L417](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L393-L417)). The model then receives the seed again at the next absolute position, rather than sampling the first new token from the discarded prefill logits.

[skythought/evals/inference_and_check.py, L424–L435](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L424-L435)

```python
    for tgt in budgets:
        need = tgt - generated
        if need > 0:
            cursor = prefill_len + generated
            new_tok = _step_generate_batch(
                model, tokenizer,
                start_ids=seed_ids, past=cache,
                steps=need, block_prefix=need,
                wait_token_id=wait_id,
                temperature=temperature, top_p=top_p,
                cache_pos_start=cursor,
            )
```

The step function samples from the logits and substitutes the continuation ID for EOS while inside this forced prefix ([skythought/evals/inference_and_check.py, L343–L361](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L343-L361)). On reaching a target the loop branches off a separate answer cache.

[skythought/evals/inference_and_check.py, L439–L446](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L439-L446)

```python
            seed_ids = new_tok[:, -1:].contiguous()

        # ---- Work on a cloned cache for answer forcing ----
        ans_cache = cache.clone() if hasattr(cache, "clone") else copy.deepcopy(cache)

        if need > 0:
            commit_pos = torch.full((B, 1), prefill_len + generated, device=model.device, dtype=torch.long)
            _ = model(
```

The answer branch commits the last sampled token, inserts the answer cue token by token and samples with the forced-prefix length set to zero ([skythought/evals/inference_and_check.py, L447–L478](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L447-L478)). The implementation uses `prefill_len + generated` both for the committed token and for the first trigger-prefix position ([skythought/evals/inference_and_check.py, L445–L459](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L445-L459)). The next budget continues from the main cache. Answer tokens do not extend the reasoning prefix. The transient clone nevertheless occupies memory during answer generation.

## What changes under HQQ?

[§5, p. 8](https://openreview.net/pdf?id=b6qQmQ2F13#page=8) specifies two-, four- and eight-bit symmetric per-channel cache quantization, groups of 64, a 128-token residual buffer and eight generations per instance. The README example requests four bits and 32 generations ([README.md, L113–L121](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/README.md#L113-L121)). Its cache bit width is independent of the eight-bit GPTQ checkpoint. The HQQ branch limits the number of input conversations per batch to one ([skythought/evals/inference_and_check.py, L616–L622](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L616-L622)), then repeats the prompt for the requested sequences and supplies a cache factory to the manual loop ([skythought/evals/inference_and_check.py, L710–L725](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L710-L725)).

The factory first constructs a dynamic cache and tries attaching a Transformers HQQ processor.

[skythought/evals/inference_and_check.py, L654–L662](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L654-L662)

```python
                proc = HQQQuantizedCacheProcessor(
                    cache=cache,
                    backend="quanto",
                    nbits=cache_config.get("nbits", 8),
                    axis_key=cache_config.get("axis_key", 1),
                    axis_value=cache_config.get("axis_value", 1),
                    q_group_size=cache_config.get("q_group_size", cache_config.get("group_size", 64)),
                    residual_length=cache_config.get("residual_length", 128),
                    compute_dtype=compute_dt,
```

The processor class is HQQ-specific even though this call passes the string `quanto`. The first fallback constructs an HQQ cache through a configuration object. A further constructor variant omits the explicit grouping argument ([skythought/evals/inference_and_check.py, L665–L689](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L665-L689)). The actual scale fitting, rounding, symmetry and residual flush behavior belong to the installed dependency. None of these calls sets an explicit symmetric-mode argument.

[skythought/evals/inference_and_check.py, L690–L692](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L690-L692)

```python
                except Exception:
                    logger.warning("HQQ cache not available; falling back to DynamicCache.")
                    return cache
```

This final fallback is consequential. The collector derives its precision label from the requested configuration.

[collect_results.py, L169–L176](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/collect_results.py#L169-L176)

```python
def compute_kv_precision(cfg: Dict[str, Any]) -> str:
    impl, cc, be_args = _get_cache_impl_and_cfg(cfg)
    if impl == 'quantized' and str(cc.get('backend','')).lower() in ('hqq','quanto'):
        bits = _first(cc,'nbits','bits',default=None)
        if bits is None:
            m = re.search(r'(\d+)', str(cc))
            bits = m.group(1) if m else '8'
        return f"hqq_{int(bits)}"
```

A run can therefore acquire an HQQ memory estimate despite using the ordinary dynamic fallback. Identifying the effective runtime cache class and preserving the warning log are necessary to interpret a particular run. Static inspection alone cannot establish which external constructor succeeded.

## What changes under R-KV?

The eviction route installs replacements for Qwen3 attention initialization, attention forward and language-model forward ([skythought/evals/cache_utils/__init__.py, L28–L37](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/__init__.py#L28-L37), [skythought/evals/cache_utils/rkv.py, L496–L513](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/rkv.py#L496-L513)). The manual generator supplies a dynamic cache ([skythought/evals/inference_and_check.py, L759–L774](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L759-L774)). The patched attention retains recent rotary queries alongside K and V ([skythought/evals/cache_utils/rkv.py, L262–L297](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/rkv.py#L262-L297)). Defaults include a query window of eight, pooling kernel seven and a mixing coefficient of 0.07 ([skythought/evals/cache_utils/rkv.py, L232–L247](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/rkv.py#L232-L247)).

When invoked, the cluster returns short caches unchanged. Above the threshold it computes scores against the historical prefix, pooling grouped queries by maximum before softmax, averaging over the recent query positions and max-pooling over neighboring key positions ([skythought/evals/cache_utils/utils.py, L4–L35](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/utils.py#L4-L35), [skythought/evals/cache_utils/rkv.py, L58–L82](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/rkv.py#L58-L82)). A separate term estimates redundancy through pairwise key cosines.

[skythought/evals/cache_utils/utils.py, L44–L51](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/utils.py#L44-L51)

```python
    k = key_states[0]
    num_heads = k.shape[0]

    k_norm = k / (k.norm(dim=-1, keepdim=True) + 1e-8)
    similarity_cos = torch.matmul(k_norm, k_norm.transpose(-1, -2))

    for h in range(num_heads):
        similarity_cos[h].fill_diagonal_(0.0)
```

The similarity helper reads batch element zero, suppresses the diagonal, finds a retained neighbor using the configured direction and converts the remaining means to a distribution ([skythought/evals/cache_utils/utils.py, L54–L90](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/utils.py#L54-L90)). For multiple sequences this term is shared by broadcasting. The attention term still carries a batch axis.

[skythought/evals/cache_utils/rkv.py, L90–L97](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/rkv.py#L90-L97)

```python
            final_score = attn_cache * self.mix_lambda - similarity_cos * (
                1 - self.mix_lambda
            )

            

            # shape: (bsz, num_kv_heads, budget - window_size)
            indices = final_score.topk(self.budget - self.window_size, dim=-1).indices
```

The selected prefix IDs gather both keys and values. The last window of exact rows is appended unconditionally ([skythought/evals/cache_utils/rkv.py, L183–L195](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/rkv.py#L183-L195)). The budget controls the length immediately after this operation. The patch does not enforce that length after every token.

The language-model forward increments a model-level length counter, performs the model call and only then computes the next compression flag ([skythought/evals/cache_utils/rkv.py, L413–L431](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/rkv.py#L413-L431), [skythought/evals/cache_utils/rkv.py, L451–L464](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/rkv.py#L451-L464)). The default trigger is divisibility by 128.

[skythought/evals/cache_utils/rkv.py, L469–L471](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/rkv.py#L469-L471)

```python
    # Set compression flag for all layers at once
    for layer in self.model.layers:
        layer.self_attn.config.compression = is_newline
```

On a flagged call the attention module updates its cache, selects the shorter tensors and assigns them to the persistent layer state ([skythought/evals/cache_utils/rkv.py, L328–L344](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/rkv.py#L328-L344)). The current attention interface still receives the local K and V variables from before that selection ([skythought/evals/cache_utils/rkv.py, L361–L375](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cache_utils/rkv.py#L361-L375)). Between flagged calls the prefix grows. A memory formula that always clips length to the configured budget describes an idealized retained cache, with no allowance for that growth or for the cosine matrix.

## From saved samples to a memory estimate

[§4, p. 7](https://openreview.net/pdf?id=b6qQmQ2F13#page=7) defines parallel scaling through majority voting. The command operates on saved answers ([skythought/evals/cli.py, L629–L655](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/cli.py#L629-L655)). It filters out unsuccessful extractions and assigns zero when fewer than G usable answers remain.

[skythought/evals/inference_and_check.py, L1093–L1102](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L1093-L1102)

```python
        extracted_answers = [handler.extract_answer(resp["content"]) for resp in all_responses]
        valid_answers = [ans for ans in extracted_answers if ans]

        if not valid_answers or len(valid_answers) < group_size:
            problem_scores[unique_id] = 0.0
            continue

        trial_successes = 0
        for _ in range(num_trials):
            sample_group = random.choices(valid_answers, k=group_size)
```

Sampling is with replacement. The scorer combines mathematically equivalent answers and treats a tie for first place as a failed trial ([skythought/evals/inference_and_check.py, L1106–L1126](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/skythought/evals/inference_and_check.py#L1106-L1126)). The separate verifier experiment in [§4.1, p. 8](https://openreview.net/pdf?id=b6qQmQ2F13#page=8) samples a subset without replacement and selects its highest reward ([score_prm_bestof.py, L524–L536](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/score_prm_bestof.py#L524-L536)). Its 13.28 GB verifier cost is conditional in the calculator. The supplied configuration has no top-level `prm` entry ([memory_config.json, L1–L4](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/memory_config.json#L1-L4), [memory_config.json, L54–L66](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/memory_config.json#L54-L66)). The calculator warns and defaults that constant to zero ([calculate_memory.py, L267–L279](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/calculate_memory.py#L267-L279)).

For the main memory calculation, the collector adds average prompt and completion lengths ([collect_results.py, L438–L438](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/collect_results.py#L438-L438)). The calculator looks up model storage using model, weight method and precision ([calculate_memory.py, L61–L88](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/calculate_memory.py#L61-L88)). R-KV clips the effective token count at the named budget ([calculate_memory.py, L98–L108](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/calculate_memory.py#L98-L108)). HQQ instead uses the model’s baseline KV size, a fixed group size of 64 and the following expression.

[calculate_memory.py, L147–L155](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/calculate_memory.py#L147-L155)

```python
        W = float(kv_kb_per_token) * 256.0

        # HQQ total bytes/token (K+V):
        #   data  : 2 * kv_width * (nbits/8)  →  (nbits/4) * kv_width
        #   scales: 2 * (kv_width/group_size) * 2 bytes(bf16)  →  (kv_width/group_size) * 4
        # Across all layers: replace kv_width by W (kv_width * n_layers).
        # ⇒ bytes/token = W*(nbits/4) + (W/group_size)*4
        bytes_per_token = W * (nbits / 4.0) + (W / float(group_size)) * 4.0
        return float(bytes_per_token)
```

W counts one side’s scalar coordinates across all layers and KV heads. The first term covers the codes of both K and V. The second pays two bytes per scale on each side. The expression matches the symmetric scale-only formula in [Appendix B, p. 16](https://openreview.net/pdf?id=b6qQmQ2F13#page=16). It charges all positions at that rate, including the residual region that the runtime asks to keep in higher precision.

[calculate_memory.py, L215–L222](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/calculate_memory.py#L215-L222)

```python
    effective_tokens = _parse_eviction_label(eviction, avg_tokens)

    # 4) KV total size (GB)
    # bytes/token * tokens * parallel sequences
    kv_total_bytes = kv_bytes_per_token * effective_tokens * group_size
    kv_size_gb = kv_total_bytes / (1024.0 ** 3)

    total_memory_gb = float(model_size_gb) + float(kv_size_gb)
```

For Qwen3-8B the lookup gives 8.94 for eight-bit weights and 144 KiB per dense token ([memory_config.json, L18–L22](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/memory_config.json#L18-L22), [memory_config.json, L54–L60](https://github.com/krafton-ai/not-all-bits-are-equal/blob/1c01319ad4d4069c8c0704ad965f25e079c4926f/memory_config.json#L54-L60)). Hence W = 36,864 and a four-bit cache costs 39,168 bytes per token under this formula. At an average total length of 10,000 and G = 4, the estimated cache occupies about 1.46 GiB. The calculator adds the weight entry once. It uses powers of 1,024 despite the GB labels. This reproduces the accounting convention, while live allocator peaks, fallback behavior and the storage of temporary answer branches remain separate questions.
