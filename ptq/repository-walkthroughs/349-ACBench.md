# 349 · Can Compressed LLMs Truly Act? An Empirical Evaluation of Agentic Capabilities in LLM Compression

[ICML 2025 manuscript](https://raw.githubusercontent.com/mlresearch/v267/main/assets/dong25k/dong25k.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v267/main/assets/dong25k/dong25k.pdf) · [pprp/ACBench at `5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3`](https://github.com/pprp/ACBench/tree/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3)

## Separate workflow generation from execution

[Sections 2.1–2.2, pp. 3–4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/dong25k/dong25k.pdf#page=3) distinguish action execution, workflow generation, long-context understanding and real-world interaction. ACBench asks which abilities change under compression. Its integrated WorfBench path measures whether a generated plan can be parsed and aligned to a reference. It stops before carrying out the proposed actions. The repository points to separate benchmark packages for the other tasks ([README.md L47–51](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/README.md#L47-L51), [README.md L85–93](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/README.md#L85-L93)).

The README iterates over seven task names and passes a checkpoint, temperature and quantization label into `acbench/node_eval.py` ([README.md L60–82](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/README.md#L60-L82)). This path exists in the checkout. The separate launcher at [scripts/gen_flow.sh L11–24](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/scripts/gen_flow.sh#L11-L24) instead names `agentbench/node_eval.py`. The generation and evaluation subcommands are distinct ([acbench/node_eval.py L225–238](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L225-L238)). The supplied scoring script uses the node metric even though both input and output filenames include the word `graph` ([scripts/eval.sh L14–26](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/scripts/eval.sh#L14-L26)).

## Determine how the checkpoint was made

[Section 2.2, p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/dong25k/dong25k.pdf#page=4) specifies 128 Pile validation sequences of length 512 and decoding temperature zero. The Qwen2.5 commands separately request GPTQ and SmoothQuant ([scripts/quant.sh L53–59](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/scripts/quant.sh#L53-L59)). Neither overrides the following quantization defaults.

[acbench/quant/llm_compressor_vllm.py L46–50](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/quant/llm_compressor_vllm.py#L46-L50)

```python
    parser.add_argument("--num_calibration_samples", type=int, default=1024)
    parser.add_argument("--max_sequence_length", type=int, default=2048)
    parser.add_argument("--quant_method", nargs="+", choices=["smoothquant", "gptq"], default=["smoothquant", "gptq"])
    parser.add_argument("--smoothing_strength", type=float, default=0.8)
    parser.add_argument("--quant_scheme", type=str, default="W8A8")
```

The method list controls which modifiers are actually appended. The GPTQ branch targets linear modules other than the language-model head. The SmoothQuant-only command adds smoothing at strength 0.8 and skips the GPTQ modifier ([acbench/quant/llm_compressor_vllm.py L9–14](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/quant/llm_compressor_vllm.py#L9-L14)). A precision in the constructed directory name ([acbench/quant/llm_compressor_vllm.py L16–21](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/quant/llm_compressor_vllm.py#L16-L21)) cannot establish that a corresponding weight quantizer ran.

[acbench/quant/llm_compressor_vllm.py L23–30](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/quant/llm_compressor_vllm.py#L23-L30)

```python
    oneshot(
        model=args.model_path,
        dataset="open_platypus",
        recipe=recipe,
        output_dir=save_dir,
        max_seq_length=args.max_sequence_length,
        num_calibration_samples=args.num_calibration_samples,
    )
```

This launcher requests Open-Platypus, up to 1,024 calibration samples, a 2,048-token limit and the default W8A8 scheme for GPTQ. The main-body calibration recipe cannot be inferred from these commands. The external library implements the actual solver.

The AWQ command gives a different, explicit configuration.

[scripts/quant.sh L75–80](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/scripts/quant.sh#L75-L80)

```bash
CUDA_VISIBLE_DEVICES=6 python acbench/quant/llm_autoawq.py \
    --model_path /data2/share/Qwen2.5/Qwen2.5-7B-Instruct \
    --zero_point True \
    --q_group_size 128 \
    --w_bit 4 \
    --version gemm 
```

The wrapper builds a path from the model name, bit width, group size and zero-point setting ([acbench/quant/llm_autoawq.py L6–17](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/quant/llm_autoawq.py#L6-L17)). It loads the checkpoint and tokenizer, calls AutoAWQ with the configuration, then saves the quantized model and tokenizer together ([acbench/quant/llm_autoawq.py L19–33](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/quant/llm_autoawq.py#L19-L33)). The group size of 128 counts weights. The wrapper supplies no calibration dataset or sequence length to establish the paper's 128-example setting. The declared `--quant_path` option ([acbench/quant/llm_autoawq.py L39–46](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/quant/llm_autoawq.py#L39-L46)) also does not select the destination in that path-building code.

## Follow the checkpoint and the prompt into generation

The parser accepts `--quantization`, defaults to zero temperature and exposes a dtype and block size ([acbench/node_eval.py L265–275](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L265-L275)). The documented command supplies temperature externally. The actual model constructor receives these options.

[acbench/node_eval.py L104–113](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L104-L113)

```python
    model = VllmOfflineModel(
        model_path=args.model_name,
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        dtype=args.dtype,
        device=args.device,
        tensor_parallel_size=args.tensor_parallel_size,
        block_size=16,
    )
```

[acbench/llm/localLLM.py L114–124](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/llm/localLLM.py#L114-L124)

```python
    def _create_llm(self) -> LLM:
        """Creates and returns an LLM instance with the specified parameters."""
        return LLM(
            model=self.model_path,
            trust_remote_code=True,
            # max_num_seqs=1,
            # max_model_len=2048,
            device=self.device,
            # quantization=self.quantization,
            tensor_parallel_size=self.tensor_parallel_size
        )
```

The quantization label is absent from the first call. In the second, the quantization keyword is commented out and the stored dtype is omitted ([acbench/llm/localLLM.py L82–89](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/llm/localLLM.py#L82-L89)). The actual checkpoint, its configuration and the backend's loading behavior determine which arithmetic runs. Changing the command's label alone leaves the shown model constructor unchanged.

The script prepends the first conversation entry and the task's two-shot examples, inserts a turn marker on odd user entries and withholds the last message as the reference ([acbench/node_eval.py L8–11](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L8-L11), [acbench/node_eval.py L81–93](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L81-L93)). The offline wrapper joins role and content strings with line breaks ([acbench/llm/localLLM.py L126–136](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/llm/localLLM.py#L126-L136)).

[acbench/llm/localLLM.py L99–106](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/llm/localLLM.py#L99-L106)

```python
        self.llm = self._create_llm()
        self.sampling_params = SamplingParams(
            temperature=self.temperature,
            top_p=self.top_p,
            max_tokens=self.max_tokens,
            stop_token_ids=[128009],
            stop=["END", "---", "\n\n"],
        )
```

These stop conditions can cut off a plan before an edge list appears. The wrapper returns the first completion, or an error object on missing output ([acbench/llm/localLLM.py L148–153](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/llm/localLLM.py#L148-L153)). The driver stores each modified query alongside its plan ([acbench/node_eval.py L129–141](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L129-L141)). On resume it skips as many gold records as there are saved predictions ([acbench/node_eval.py L115–127](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L115-L127)). A changed temperature or checkpoint with the same prediction path can therefore reuse earlier outputs. The paths in [README.md L70–81](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/README.md#L70-L81) include the model basename and task, with no separate temperature component.

## Parse and align both plans

The evaluator takes the last gold conversation message and extracts the prediction from either a JSON workflow or a JSONL chat response. It checks equal counts and pairs records by position ([acbench/node_eval.py L155–177](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L155-L177), [acbench/node_eval.py L182–187](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L182-L187)). There is no identifier join to detect reordered cases.

[acbench/node_eval.py L185–194](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L185-L194)

```python
            if eval_type == "node":
                gold_graph_workflow = workflow_to_graph_list(gold_plan[i])
                pred_graph_workflow = workflow_to_graph_list(pred_plan[i])
                # print(f"gold_graph_workflow:{gold_graph_workflow}")
                # print(f"pred_graph_workflow:{pred_graph_workflow}")
                if pred_graph_workflow == []:
                    continue
                eval_result = t_eval_nodes(
                    pred_graph_workflow, gold_graph_workflow, sentence_model
                )
```

Even the node branch calls the graph parser. The separate helper at [acbench/node_eval.py L14–26](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L14-L26) strips a terminal finish step. The active parser checks for the case-sensitive substring `Node`, captures numbered lines and leaves the finish removal commented out ([acbench/node_eval.py L29–45](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L29-L45)).

[acbench/node_eval.py L47–56](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L47-L56)

```python
        node_workflow.insert(0, "START")
        node_workflow.append("END")

        edge_pattern = re.compile(r"\(\s*(\d+|START)\s*,\s*(\d+|END)\s*\)")

        edge_matches = edge_pattern.findall(workflow)

        if len(edge_matches) == 0:
            print("edge_workflow is empty")
            return []
```

It converts edge endpoint names to the boundary indices ([acbench/node_eval.py L58–75](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L58-L75)). A predicted sequence with correct steps and no recognized edge is discarded before semantic matching. A nonempty graph can pass the parser even with an incomplete edge set. The optional graph branch uses a different scoring function ([acbench/node_eval.py L195–204](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L195-L204), [acbench/evaluator/graph_evaluator.py L92–138](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/evaluator/graph_evaluator.py#L92-L138)).

## Score node content and order

The node evaluator generates reference trajectories, removes boundary markers from the prediction and keeps the precision and recall belonging to the highest F1 ([acbench/evaluator/graph_evaluator.py L143–160](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/evaluator/graph_evaluator.py#L143-L160)). It applies a size shortcut to the gold graph.

[acbench/evaluator/graph_evaluator.py L16–19](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/evaluator/graph_evaluator.py#L16-L19)

```python
def all_topological_sorts(graph: Dict[str, List[str]]) -> List[List[str]]:
    # Return the nodes if there are 10 or more nodes
    if len(graph["nodes"]) >= 10:
        return [graph["nodes"]]
```

That count includes the two inserted markers. With eight real steps the shortcut therefore keeps the original ten-element gold list, markers included. Below the cutoff, the code materializes all topological orders, removes the markers, then retains the first 20 ([acbench/evaluator/graph_evaluator.py L21–43](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/evaluator/graph_evaluator.py#L21-L43)). Thus even a perfectly ordered eight-step prediction matching every real step can have recall limited to $8/10$.

The scoring script selects `all-mpnet-base-v2` ([scripts/eval.sh L18–22](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/scripts/eval.sh#L18-L22)). Sentence embeddings yield pairwise cosine scores clipped below at zero ([acbench/evaluator/graph_evaluator.py L56–71](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/evaluator/graph_evaluator.py#L56-L71)).

[acbench/evaluator/graph_evaluator.py L74–79](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/evaluator/graph_evaluator.py#L74-L79)

```python
    for i in range(len_pred):
        for j in range(len_gt):
            if bert_score_matrix[i][j] > match_threshold:
                G.add_edge(i, str(j), weight=bert_score_matrix[i][j])
    max_weight_matching = nx.max_weight_matching(G)
    pred_to_gt_mapping = dict()
```

Only similarities strictly above 0.6 enter the matching graph. NetworkX finds a maximum-weight matching. Each unmatched prediction receives index $-1$ ([acbench/evaluator/graph_evaluator.py L80–90](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/evaluator/graph_evaluator.py#L80-L90)). The ordered score then seeks an increasing chain of gold indices in prediction order.

[acbench/evaluator/graph_evaluator.py L177–188](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/evaluator/graph_evaluator.py#L177-L188)

```python
    if order:
        dp = np.ones(len_pred)
        for i in range(len_pred):
            for j in range(i):
                if pred_to_gt_mapping[i] == -1 or pred_to_gt_mapping[j] == -1:
                    continue
                if pred_to_gt_mapping[i] > pred_to_gt_mapping[j]:
                    dp[i] = max(dp[i], dp[j] + 1)
        correct_count = int(max(dp))

        recall, precision = correct_count / len(gt_plan), correct_count / len(pred_plan)
        f1_score = 2 * recall * precision / (recall + precision)
```

Initialization creates a one-element chain even for an unmatched node. With two predicted steps, two reference steps and no matching edge in the similarity graph, the mapping is $[-1,-1]$. No update occurs and the maximum remains one. Precision, recall and F1 are each 0.5. This example assumes successful parsing on both sides. A parsed prediction with no real steps has a different hazard because the maximum of an empty array is undefined.

[acbench/node_eval.py L206–218](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/node_eval.py#L206-L218)

```python
            all_precision += eval_result["precision"]
            all_recall += eval_result["recall"]
            all_f1_score += eval_result["f1_score"]
            pbar.update(1)
    all_precision /= len(gold_plan)
    all_recall /= len(gold_plan)
    all_f1_score /= len(gold_plan)
    result = {
        "precision": all_precision,
        "recall": all_recall,
        "f1_score": all_f1_score,
    }
    json.dump(result, open(eval_output, "w"), indent=4, ensure_ascii=False)
```

The three scores are averaged separately over **all** gold cases. A missing predicted graph skips the additions but remains in the denominator. Pairing one perfect case with one formatting failure gives mean F1 of 0.5. Pairing it with the two-step unmatched example gives 0.75. The metric combines formatting, semantic similarity and order in a way that can reward an incorrect but parseable response.

## Check the three diagnostic quantities independently

[Equation 4, p. 4](https://raw.githubusercontent.com/mlresearch/v267/main/assets/dong25k/dong25k.pdf#page=4) exponentiates the entropy of normalized singular values of a matrix $A$. The rank script's Transformers branch reads the first model output despite requesting hidden states ([acbench/analysis/analyze_rank/analyze_official_erank.py L60–68](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_rank/analyze_official_erank.py#L60-L68), [acbench/analysis/analyze_rank/analyze_official_erank.py L91–102](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_rank/analyze_official_erank.py#L91-L102)). After centering and row normalization it uses a token Gram matrix.

[acbench/analysis/analyze_rank/analyze_official_erank.py L123–134](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_rank/analyze_official_erank.py#L123-L134)

```python
        # Compute Gram matrix instead of covariance matrix
        Z = torch.nn.functional.normalize(R, dim=1)  # Shape: [n_tokens, hidden_dim]
        B = torch.matmul(Z, Z.T) / Z.shape[0]        # Shape: [n_tokens, n_tokens]
        
        # Calculate effective rank using eigenvalues of B
        eig_val = torch.linalg.eigvalsh(B)  # Eigenvalues of B (same as non-zero eigenvalues of A)
        eig_val = eig_val[eig_val > 1e-8]   # Filter out near-zero eigenvalues
        eig_val = eig_val / eig_val.sum()   # Normalize eigenvalues
        
        # Compute entropy and effective rank
        entropy = -(eig_val * torch.log(eig_val)).nansum().item()
        erank = math.exp(entropy)
```

For normalized rows $Z$, nonzero eigenvalues of $ZZ^\top/n$ are $\sigma_i(Z)^2/n$. Apart from thresholding, this implements the equation for the Gram matrix. Using $Z$ directly would weight directions by singular values instead of their squares. The vLLM branch loads saved logits and bypasses the rank append ([acbench/analysis/analyze_rank/analyze_official_erank.py L149–164](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_rank/analyze_official_erank.py#L149-L164)). An empty rank list receives zero ([acbench/analysis/analyze_rank/analyze_official_erank.py L175–181](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_rank/analyze_official_erank.py#L175-L181)). The separate quantized example defines `compute_erank` ([acbench/analysis/analyze_rank/analyze_quant_erank.py L23–31](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_rank/analyze_quant_erank.py#L23-L31)) but invokes `compute` ([acbench/analysis/analyze_rank/analyze_quant_erank.py L47–51](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_rank/analyze_quant_erank.py#L47-L51), [acbench/analysis/analyze_rank/analyze_quant_erank.py L62–64](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_rank/analyze_quant_erank.py#L62-L64), [acbench/analysis/analyze_rank/analyze_quant_erank.py L75–77](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_rank/analyze_quant_erank.py#L75-L77)), a name absent from its imports ([acbench/analysis/analyze_rank/analyze_quant_erank.py L1–6](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_rank/analyze_quant_erank.py#L1-L6)).

[Equation 5, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/dong25k/dong25k.pdf#page=5) compares the two top-$k$ sets by intersection over union. The token correlation helper fixes the original model's selected indices.

[acbench/analysis/analysis_logits/vis_logis_diff.py L310–318](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analysis_logits/vis_logis_diff.py#L310-L318)

```python
            for seq in range(N):
                # Get top-k indices based on before-quantization logits
                top_k_indices = np.argsort(before_logits[seq])[-k:]
                
                # Calculate correlations for top-k tokens
                kendall, _ = kendalltau(before_logits[seq][top_k_indices], 
                                      after_logits[seq][top_k_indices])
                spearman, _ = spearmanr(before_logits[seq][top_k_indices], 
                                      after_logits[seq][top_k_indices])
```

Reversing the order of the same three distinct top tokens gives Jaccard one and both rank correlations minus one. The plotting entry point reads a saved CSV with the helper call commented out ([acbench/analysis/analysis_logits/vis_logis_diff.py L392–401](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analysis_logits/vis_logis_diff.py#L392-L401)). This script alone does not verify the paper's Jaccard computation.

[Equations 6–7, p. 5](https://raw.githubusercontent.com/mlresearch/v267/main/assets/dong25k/dong25k.pdf#page=5) define temperature-scaled probabilities and energy. The energy helper implements $-T\log\sum_i\exp(z_i/T)$ along the vocabulary dimension ([acbench/analysis/analyze_energy/run_energy_analysis.py L9–24](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_energy/run_energy_analysis.py#L9-L24)). The driver uses Phi-3.5 with a separate four-bit loading option, WikiText samples and padded sequences of length 256 ([acbench/analysis/analyze_energy/run_energy_analysis.py L142–171](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_energy/run_energy_analysis.py#L142-L171), [acbench/analysis/analyze_energy/run_energy_analysis.py L185–198](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_energy/run_energy_analysis.py#L185-L198), [acbench/analysis/analyze_energy/run_energy_analysis.py L214–228](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_energy/run_energy_analysis.py#L214-L228)).

[acbench/analysis/analyze_energy/run_energy_analysis.py L243–249](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_energy/run_energy_analysis.py#L243-L249)

```python
            for logits in all_logits:
                if position < logits.size(0):
                    in_dist_logits.append(logits[position])
                    
                    permuted_logits = logits[position].clone()
                    permuted_logits = permuted_logits[torch.randperm(permuted_logits.size(0))]
                    out_dist_logits.append(permuted_logits)
```

[acbench/analysis/analyze_energy/run_energy_analysis.py L254–258](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_energy/run_energy_analysis.py#L254-L258)

```python
            in_dist_logits = torch.stack(in_dist_logits)
            out_dist_logits = torch.stack(out_dist_logits)
            
            energy_in = calculate_energy(in_dist_logits)
            energy_out = calculate_energy(out_dist_logits)
```

Permuting the vocabulary preserves the sum of exponentials exactly in real arithmetic. Thus the shuffled comparison can change the winning token while leaving energy unchanged. The original-versus-compressed plots at [acbench/analysis/analyze_energy/run_energy_analysis.py L284–304](https://github.com/pprp/ACBench/blob/5f7b4be1c0ce440a6a14ded4ed03ff1b272f3bb3/acbench/analysis/analyze_energy/run_energy_analysis.py#L284-L304) compare two models' distributions. The paper's paired absolute energy difference requires keeping the same example and position aligned across both models.
