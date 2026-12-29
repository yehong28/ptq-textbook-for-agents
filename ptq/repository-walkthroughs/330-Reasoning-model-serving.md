# RLM Serving | What counts as a token when the reasoning stays hidden?

**Qi Li, Junpan Wu, Xiang Liu, Yuxin Wang, Zeyu Li, Yuhan Chen, Shaohuai Shi, Zhenheng Tang and Xiaowen Chu.** *Reasoning Language Model Inference Serving Unveiled: An Empirical Study*, ICLR 2026. [Paper](https://openreview.net/pdf?id=6CGjZYp6ft) · [Local manuscript text](https://openreview.net/pdf?id=6CGjZYp6ft)

**Release.** [lqinfdim/RLMServing at `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`](https://github.com/lqinfdim/RLMServing/tree/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac) is a snapshot at `ptq/codebases/collection/lqinfdim/RLMServing/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`. This static reading follows a 7B pilot from server launch through a GSM8K request, streamed response, accuracy parser and CSV. The [release checklist](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/README.md#L24-L27) covers the pilot and core benchmark. The quantization experiments require additional server configurations. No code was executed.

## 1. Select one checkpoint, then sweep requests

**Main body.** [§§3.1–4, pp. 3–4](https://openreview.net/pdf?id=6CGjZYp6ft#page=3) compare ordinary and reasoning models using OpenAI-compatible engines. The pilot varies model size, token budget and batch size. The comparison with Qwen2.5-Math-7B requires a second model alongside the distilled reasoning checkpoint.

[pilot-study/7b-rllm.sh, L6–L12](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/pilot-study/7b-rllm.sh#L6-L12) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```bash
bash "${SCRIPT_DIR}/start-vllm-service.sh" \
  --model_id "deepseek-ai/DeepSeek-R1-Distill-Qwen-7B" \
  --port "9019" \
  --gpu_devices "2,3" \
  --tp_size "2" \
  --gpu_memory_utilization "0.9" \
  --max_model_len "32768" \
```

[pilot-study/7b-rllm.sh, L16–L18](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/pilot-study/7b-rllm.sh#L16-L18) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```bash
  --batch_size "64" \
  --max_token_nums "256,512,1024,2048,4096,8192,16384,20480" \
  --datasets "gsm8k,math500,aime24,gpqa" \
```

**Comparison.** The 7B script starts a single reasoning model with two-way tensor parallelism. The [14B](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/pilot-study/14b-rllm.sh#L6-L18) and [32B](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/pilot-study/32b-rllm.sh#L6-L18) launchers select four and eight devices and client batches of 16 and 32. All three include 256 tokens, consistent with the 0.25K tick in [Fig. 1, p. 4](https://openreview.net/pdf?id=6CGjZYp6ft#page=4) even though the surrounding prose starts at 0.5K. The 32,768-token model limit and each request's completion limit serve different purposes.

[pilot-study/start-vllm-service.sh, L99–L100](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/pilot-study/start-vllm-service.sh#L99-L100) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```bash
  local -a serve_cmd
  serve_cmd=(vllm serve "$MODEL_ID" --dtype bfloat16 --api-key "$API_KEY" --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" --tensor-parallel-size "$TP_SIZE" --max-model-len "$MAX_MODEL_LEN" --enable-reasoning --reasoning-parser deepseek_r1 --task generate --host "$API_HOST" --port "$PORT")
```

The [launcher starts the background service and checks for a process after a fixed wait](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/pilot-study/start-vllm-service.sh#L102-L119). It [loops over datasets before stopping that service](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/pilot-study/start-vllm-service.sh#L132-L152). Each dataset [gets a separate Python invocation per budget](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/pilot-study/benchmark-rllm.sh#L39-L55).

[pilot-study/benchmark-rllm.sh, L56–L62](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/pilot-study/benchmark-rllm.sh#L56-L62) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```bash
    --max_token_num "$max_token_num" \
    --batch_size "$BATCH_SIZE" \
    --serving_framework vllm \
    --is_reasoning_llm True \
    --api_key "$API_KEY" \
    --output_path "${ROOT_DIR}/pilot-study/outputs/benchmark_output" \
    --csv_path "${ROOT_DIR}/pilot-study/logs/benchmark_results.csv"
```

The shell explicitly selects vLLM and reasoning mode. The [Python framework argument](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/main.py#L84-L87) is a logging choice. A switch there alone would leave the actual server unchanged.

## 2. Fix the examples and the offered load

**Main body.** [§3.1 and §4, pp. 3–4](https://openreview.net/pdf?id=6CGjZYp6ft#page=3) use four question sets and compare different batch sizes. The [async entry point](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/main.py#L262-L284) constructs a [collector and task instance](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/main.py#L139-L157) from the [dataset registry](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/datasets.py#L747-L757). Preparation must [succeed before any requests](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/main.py#L193-L216).

[main.py, L49–L53](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/main.py#L49-L53) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```python
    parser.add_argument('--capacity', type=int, default=100,
                        help='Number of data points from the dataset to use (-1 for all).')
    # repeat 3 times
    parser.add_argument('--repeat_time', type=int, default=3,
                        help='Number of times to repeat processing each question.')
```

The wrappers leave these defaults intact. The [loader selects the leading examples up to capacity](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/datasets.py#L218-L235). For 100 available examples and 64 concurrent calls this yields waves of 64 and 36 on each of three passes. Repetitions reuse the questions. [GPQA selects Diamond's train split](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/datasets.py#L611-L623) despite the [general split default](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/main.py#L76-L79).

[asu_perf_benchmark_suite/datasets.py, L241–L246](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/datasets.py#L241-L246) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```python
    def _read_prompt_file(self, default_path):
        """Reads prompt from file specified in args, or uses default."""
        prompt_path = getattr(self.args, 'prompt_path', default_path) # Use arg if exists
        if not prompt_path:
            print(f"Warning: No prompt path specified, using empty prompt.")
            return ""
```

[GSM8K passes a default examples file](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/datasets.py#L285-L303), but the parser creates `prompt_path=None`. The attribute exists, so `getattr` returns `None` and the template becomes empty. The actual prompt still asks the model to follow examples.

[asu_perf_benchmark_suite/datasets.py, L274–L279](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/datasets.py#L274-L279) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```python
                tasks = [
                    self._handle_item(session, item, fd)
                    for item in batch_items
                ]
                if tasks:
                    await asyncio.gather(*tasks)
```

The [outer loop slices successive batches](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/datasets.py#L263-L272), while the [connection pool limits simultaneous per-host access](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/main.py#L211-L216). Each wave waits for its slowest request. The batch argument controls client concurrency and does not fix how many sequences the engine schedules on each decode step.

## 3. Separate answer content from internal work

**Main body.** [§3.2, p. 4](https://openreview.net/pdf?id=6CGjZYp6ft#page=4) defines ASU through task accuracy, provider throughput and user latency. Under its visibility assumption the user waits through reasoning before seeing any answer.

[asu_perf_benchmark_suite/metrics.py, L197–L204](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L197-L204) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```python
    data = {
        'model': args.model_name,
        'messages': [{"role": "user", "content": input_prompt}],
        'temperature': args.temperature,
        'top_p': args.top_p,
        'max_tokens': args.max_token_num,
        'stream': True,
        # Add other parameters like 'stop' if needed
```

The [request timer starts before posting to chat completions](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L189-L196). [Temperature 0.6 and top-p 0.95](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/main.py#L60-L67) apply to the full completion. The client [timestamps incoming stream lines](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L216-L238) and [records the first nonempty field of each type](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L239-L249).

[asu_perf_benchmark_suite/metrics.py, L252–L257](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L252-L257) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```python
                                        if content_piece:
                                            final_content_response.append(content_piece)
                                            content_tokens += 1
                                        if reasoning_piece:
                                            reasoning_content_response.append(reasoning_piece)
                                            reasoning_tokens += 1
```

[asu_perf_benchmark_suite/metrics.py, L275–L281](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L275-L281) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```python
                if args.is_reasoning_llm:
                    metrics.output_tokens = content_tokens + reasoning_tokens
                    if args.is_cot_visible:
                        valid_times = [t for t in [first_content_token_time_raw, first_reasoning_token_time_raw] if t is not None]
                        metrics.first_token_time = min(valid_times) if valid_times else None
                    else:
                        metrics.first_token_time = first_content_token_time_raw
```

**Comparison.** [Hidden reasoning is the default](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/main.py#L70-L73). The variable called `first_token_time` therefore implements first **visible** content in the pilot. Visible reasoning would select the earlier field. Only [concatenated answer content](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L263-L272) reaches [the caller](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L282-L286). A reasoning-only response has an output count and duration but no visible time. The [mean TTFT excludes missing times](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L149-L161). A short budget can thus change which requests enter that mean.

## 4. Interpret the two rates and two latency clocks

**Main body.** [Serving metrics, p. 3 and §3.2, p. 4](https://openreview.net/pdf?id=6CGjZYp6ft#page=3) put throughput on the provider side and E2E duration and TTFVT on the user side. The code has two plausible CSV quantities for each of throughput and duration.

[asu_perf_benchmark_suite/metrics.py, L154–L160](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L154-L160) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```python
        total_tokens_for_rps = total_input_tokens + total_output_tokens

        stats = {
            "requests_per_second": len(self.metrics) / total_time_e2e if total_time_e2e > 0 else 0,
            "tokens_per_second": total_tokens_for_rps / total_time_e2e if total_time_e2e > 0 else 0,
            "avg_request_latency": sum(valid_latencies) / len(valid_latencies) if valid_latencies else 0,
            "avg_ttft": sum(valid_ttfts) / len(valid_ttfts) if valid_ttfts else 0, # Based on calculated TTFT
```

[asu_perf_benchmark_suite/metrics.py, L163–L167](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L163-L167) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```python
            "total_generation_time": total_gen_time,
            "end_to_end_latency": total_time_e2e,
            # system_tokens_per_second uses the calculated output tokens
            "system_tokens_per_second": (total_output_tokens / total_gen_time if total_gen_time > 0 else 0),
            "system_tpot": self.system_metrics.system_tpot or 0, # Uses calculated system_tpot
```

The [aggregator takes extrema across requests](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L100-L126). [System clocks](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L60-L70) and [request clocks](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L24-L36) imply the following readings.

| Statistic | Numerator or event | Interval or aggregation |
| --- | --- | --- |
| `tokens_per_second` | Prompt whitespace fields plus answer and reasoning pieces | Earliest request start to last completion |
| `system_tokens_per_second` | Answer plus reasoning pieces | Earliest selected first token to last completion |
| `avg_request_latency` | Each request's elapsed time | Mean of valid durations |
| `end_to_end_latency` | Full client run across waves and repeats | Last completion minus earliest request start |

[Prompt length is estimated by splitting on whitespace](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L263-L268). Output counts increment per nonempty delta field. Neither is guaranteed to equal model tokenizer counts. For a single request with hidden reasoning, system TPS credits the reasoning pieces while its denominator starts only at the first answer piece. This distinction matters when comparing budgets. [The reporter prints both rates](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/utils.py#L50-L67), so assigning a plotted TPS series to a specific field requires experiment records.

## 5. Recover accuracy from persisted output

**Main body.** [§3.2, p. 4](https://openreview.net/pdf?id=6CGjZYp6ft#page=4) leaves correctness to each task. For GSM8K the [writer stores question, answer and reference, with an error placeholder on failure](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/datasets.py#L303-L335). The [parser scans those records and counts question markers](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/datasets.py#L337-L382).

[asu_perf_benchmark_suite/datasets.py, L167–L173](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/datasets.py#L167-L173) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```python
    pattern = r'\d*\.?\d+'
    pred_list = re.findall(pattern, pred_str)
    if not pred_list: return False
    pred = pred_list[-1].rstrip('.').replace(',', '').strip()
    ans_list = re.findall(pattern, ans_str)
    if not ans_list: return False # Gold answer must contain a number
    gold = ans_list[-1].rstrip('.').replace(',', '').strip()
```

[asu_perf_benchmark_suite/datasets.py, L174–L177](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/datasets.py#L174-L177) · commit `ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac`

```python
    try:
        if not pred or not gold: return False # Handle empty strings after cleaning
        return float(pred) == float(gold)
    except ValueError: return pred == gold # Fallback to string comparison
```

This is a last-number comparison. A minus sign is outside the pattern and a comma can split a number before cleaning. [Non-200 responses can still contribute timing records](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/metrics.py#L288-L297). The [runner evaluates after collection](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/main.py#L226-L256), and [correct divided by parsed](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/utils.py#L11-L24) is reported alongside [attempts and parsed records in the CSV](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/asu_perf_benchmark_suite/utils.py#L77-L112). Each repetition contributes separately.

## 6. Locate the quantization boundary

[§5.1 and Fig. 3, pp. 6–7](https://openreview.net/pdf?id=6CGjZYp6ft#page=6) assess GPTQ INT4, AWQ 4-bit, FP8 and BitsAndBytes 4-bit linear weights. [§5.2 and Fig. 4, p. 7](https://openreview.net/pdf?id=6CGjZYp6ft#page=7) assess vLLM FP8 E5M2 and E4M3 KV storage. The [pilot command](https://github.com/lqinfdim/RLMServing/blob/ded058b2fc113dd0bfd2cbc9466c2a83b0c16dac/pilot-study/start-vllm-service.sh#L99-L106) requests bfloat16 and a DeepSeek reasoning parser. It supplies neither a weight quantization recipe nor a KV dtype. A separately prepared checkpoint or externally configured server could use the same client. The release does not establish the exact checkpoint conversions, cache scales, low-precision execution, SGLang launches or the complete paired-model sweep. This is a **partial release for the paper's quantization experiments** with a traceable pilot measurement path.
