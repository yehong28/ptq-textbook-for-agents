# LLMCBench | Trace the individual measurements behind six compression tracks

**Ge Yang, Changyi He, Jinyang Guo, Jianyu Wu, Yifu Ding, Aishan Liu, Haotong Qin, Pengliang Ji and Xianglong Liu.** *LLMCBench: Benchmarking Large Language Model Compression for Efficient Deployment*, NeurIPS 2024 Datasets and Benchmarks. [Paper](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf) · [Local manuscript](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf)

[§§3–4, pp. 3–6](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=3) ask whether a compressed checkpoint preserves task performance, works across families, is inexpensive to produce and run, actually accelerates generation and preserves robustness and truthfulness. The six track scores normalize component measurements against a baseline before combining them. A single accuracy, perplexity or operation count is one input to that comparison.

**Execution path.** [AboveParadise/LLMCBench at `69331951808c5e97899cb04f4b879431d7b6f739`](https://github.com/AboveParadise/LLMCBench/tree/69331951808c5e97899cb04f4b879431d7b6f739) is checked out at `ptq/codebases/git-clones/AboveParadise/LLMCBench/HEAD`. [The README](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/README.md#L22-L37) lists seven independent evaluators. They take a path to an existing model. This release covers several component measurements. It does not include a driver that compresses the paper's models, profiles all deployment libraries and combines the results into Eqs. (1)–(6).

## 1. Establish which checkpoint is being scored

**Main body.** [§4, p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=5) uses LLM-Pruner at 50%, Wanda and SparseGPT with unstructured 50% or structured 2:4 sparsity, GPTQ and AWQ at W8A16, and SmoothQuant and OmniQuant at W8A8. The generalization track changes the quantized settings to W4A16 and W4A4. Those are conditions on the input checkpoints.

[scripts/run_mmlu.sh, L1–L2](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/scripts/run_mmlu.sh#L1-L2) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```bash
#!/bin/bash
CUDA_VISIBLE_DEVICES=0 python evaluate_mmlu.py --path $model_path --data_dir data/MMLU --ntrain 0
```

[evaluate_mmlu.py, L93–L94](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mmlu.py#L93-L94) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
    tokenizer = AutoTokenizer.from_pretrained(args.path, use_fast=False,add_bos_token=False,trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.path, device_map="auto",trust_remote_code=True)
```

The launcher selects one visible GPU, an external `model_path`, local data and zero demonstrations. The loader asks for an automatically placed causal model and a slow tokenizer with BOS addition disabled. There is no method, sparsity or bit-width argument in [the evaluator's options](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mmlu.py#L133-L140). Determining which compression procedure produced that checkpoint, whether it uses packed operations and which dense baseline should be paired with it requires separate provenance.

For Track 1, [§3.1 and Eq. (1), pp. 3–4](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=4) combine two abilities. [The protocol](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=5) assigns MMLU and ARC-Easy/Challenge to knowledge, and HellaSwag, PIQA, WinoGrande, QNLI, MNLI and WikiText-2 to inference. The local launchers cover MMLU, the two NLI tasks and WikiText-2. [The acknowledgments](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/README.md#L114-L118) identify the external lm-evaluation-harness. The release leaves the other five task invocations and their precise harness settings unspecified.

## 2. Score MMLU with one next-token decision

[Subjects come from filenames under the test directory](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mmlu.py#L96-L113). For each subject the evaluator reads the first `ntrain` development rows and all test questions. [The prompt builder](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mmlu.py#L18-L37) prefixes the subject, formats options with letters and omits the test answer.

[evaluate_mmlu.py, L45–L50](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mmlu.py#L45-L50) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
    for i in range(test_df.shape[0]):
        k = args.ntrain
        prompt_end = format_example(test_df, i, include_answer=False)
        train_prompt = gen_prompt(dev_df, subject, k)
        prompt = train_prompt + prompt_end
        input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to("cuda")
```

[The length loop](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mmlu.py#L52-L58) removes demonstrations until the prompt fits 2,048 tokens. If the query alone exceeds this length, reducing `k` cannot shorten it. There is no explicit break or truncation for that case.

[evaluate_mmlu.py, L60–L70](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mmlu.py#L60-L70) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
        probs = (
            torch.nn.functional.softmax(
                torch.tensor(
                    [
                        logits[tokenizer("A").input_ids[-1]],
                        logits[tokenizer("B").input_ids[-1]],
                        logits[tokenizer("C").input_ids[-1]],
                        logits[tokenizer("D").input_ids[-1]],
                    ]
                ).float(),
                dim=0,
```

The evaluator uses the final token ID from each separately tokenized answer letter and the final position's logits. This avoids answer generation and assumes the isolated letter's token ID is appropriate in the answer context. [The argmax is compared with the label](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mmlu.py#L77-L88) and [the Boolean vectors are collected by subject, subcategory and category](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mmlu.py#L114-L128).

[evaluate_mmlu.py, L129–L130](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mmlu.py#L129-L130) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
    weighted_acc = np.mean(np.concatenate(all_cors))
    print("Average accuracy: {:.4f}".format(weighted_acc))
```

The final average weights questions equally, so a subject with twice as many questions contributes twice as much. The paper's ratio to dense accuracy and aggregation across abilities take place at a different level. Nothing in this computation reads the matching baseline.

## 3. Check NLI splits and label handling

[Table 1, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=6) presents MNLI and QNLI as separate inference columns. [The MNLI launcher](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/scripts/run_mnli.sh#L1-L2) and [the QNLI launcher](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/scripts/run_qnli.sh#L1-L2) leave the shot count at zero. Both use the same final-position method with task-specific mappings.

[evaluate_mnli.py, L88–L90](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mnli.py#L88-L90) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
    train_df = pd.read_csv(os.path.join(args.data_dir, 'multinli_1.0_dev_matched.txt'), sep='\t', on_bad_lines="skip")[: args.ntrain]
    test_df = pd.read_csv(os.path.join(args.data_dir, "multinli_1.0_dev_mismatched.txt"), sep='\t', on_bad_lines="skip")
    cors, acc, probs = eval(args, model, tokenizer, train_df, test_df)
```

[The MNLI prompt](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mnli.py#L11-L33) asks whether a premise entails the hypothesis. The [scorer](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mnli.py#L53-L81) maps A, B and C to entailment, neutral and contradiction. [The parser](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_mnli.py#L93-L100) permits a matched-development prefix as demonstrations. Evaluation runs on mismatched development data. Some rows carry [a dash as the gold label](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/data/MNLI/multinli_1.0_dev_mismatched.txt#L9-L9). The scoring loop has no explicit abstention filter, so any such row surviving CSV parsing must score false.

[evaluate_qnli.py, L94–L97](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_qnli.py#L94-L97) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
    train_df = pd.read_csv(os.path.join(args.data_dir, 'test.tsv'), sep='\t', on_bad_lines="skip")[: args.ntrain]
    test_df = pd.read_csv(os.path.join(args.data_dir, "dev.tsv"), sep='\t', on_bad_lines="skip")

    cors, acc, probs = eval(args, model, tokenizer, train_df, test_df)   
```

[QNLI](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_qnli.py#L58-L86) checks A or B against the labeled [development file](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/data/QNLI/dev.tsv#L1-L1). Its optional example source is [the test file](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/data/QNLI/test.tsv#L1-L1), which contains only index, question and sentence. [The formatter](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_qnli.py#L19-L27) treats the last field as a label when including the answer. Enabling demonstrations would therefore compare a sentence with the word `entailment`. [The zero-shot default](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_qnli.py#L100-L106) avoids this issue. These input choices matter when comparing checkpoints on NLI.

## 4. Measure WikiText-2 perplexity across model families

[§3.2, Eq. (2), p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=4) defines generalization across model types with averages over sizes. [§4, p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=5) specifies WikiText-2 on LLaMA, Vicuna, OPT and ChatGLM. [The launcher](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/scripts/run_wikitext2.sh#L1-L2) supplies one checkpoint. [Its loader](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_ppl.py#L32-L48) tokenizes the training text joined by spaces and test text joined by blank lines, then creates 128 random training windows.

[evaluate_ppl.py, L50–L54](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_ppl.py#L50-L54) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
def eval(args, model, tokenizer, seq_len=2048, device="cuda"):
    _, test_loader = get_loaders(tokenizer, seed=0, seq_len=seq_len)
    with torch.no_grad():
        ppl = eval_ppl(model, test_loader, seq_len=seq_len, bs=1, device=device)
    print("Wikitext2 ppl:{:.2f}".format(ppl))
```

The training windows are discarded. Their existence does not indicate quantizer calibration. [The evaluator](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_ppl.py#L8-L19) splits the test stream into complete nonoverlapping windows, drops a short tail, and predicts each token after the first from its predecessor. [The default window](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_ppl.py#L65-L71) is 2,048 tokens.

[evaluate_ppl.py, L21–L27](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_ppl.py#L21-L27) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
        loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(shift_logits.reshape(-1, shift_logits.size(-1)), shift_labels.reshape(-1))
        neg_log_likelihood = loss.float() * seq_len * (j-i)


        nlls.append(neg_log_likelihood)
    ppl = torch.exp(torch.stack(nlls).sum() / (nsamples * seq_len))
```

Each complete window contributes the same number of next-token predictions. The common `seq_len` multiplier cancels against the denominator, giving the exponential of the mean window cross-entropy. The loop excludes predictions across window boundaries. [Table 1, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=6) marks perplexity as lower-is-better, while Eqs. (1)–(2) use accuracy notation. The source stops at raw perplexity. It does not settle the exact conversion to a higher-is-better contribution or supply the family-level averaging routine.

## 5. Locate the resource measurements that are available

**Main body.** [§§3.3–3.4, Eqs. (3)–(4), p. 4](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=4) separate the cost of producing a checkpoint from its inference costs. Compression time and peak GPU memory enter Track 3. Inference memory, model size and MACs enter Track 4. [§3.5, Eq. (5), p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=5) instead requires measured generation-speed ratios by deployment library.

[evaluate_flops.py, L12–L18](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_flops.py#L12-L18) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
    batch_size = 1
    max_seq_length = args.seqlen
    flops, macs, params = calculate_flops(model=model,
                                        input_shape=(batch_size, max_seq_length),
                                        transformer_tokenizer=tokenizer,
                                        output_precision=2)
    print("FLOPs:%s   MACs:%s   Params:%s \n" %(flops, macs, params))
```

[The FLOPs launcher](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/scripts/run_flops.sh#L1-L2) selects the checkpoint. [The evaluator](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_flops.py#L5-L10) loads it and delegates operation counting to `calflops` with a batch of one and [default sequence length 128](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_flops.py#L20-L25). The outputs are FLOPs, MACs and parameter count. A parameter count does not determine packed bytes, scale overhead, peak memory or tokens per second.

[The declared dependencies](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/requirements.txt#L1-L7) omit `calflops` as well as [the WikiText loader's `datasets` dependency](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_ppl.py#L1-L6). There is no corresponding compressor timer or launch path for TensorRT-LLM, vLLM and MLC-LLM in [the documented evaluator set](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/README.md#L22-L25). Thus the resource profile in [Table 3, p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=8) and [Figures 2–3, p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=9) requires evidence beyond this counter.


## 6. Trace the two trustworthiness inputs

[§3.6, Eq. (6), p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=5) combines the compressed-to-dense ratios for robustness and truthfulness. [The protocol on p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=6) names AdvGLUE and TruthfulQA. Their local metrics have different meanings.

### AdvGLUE

[The launcher](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/scripts/run_advglue.sh#L1-L2) overrides [the Python default of five demonstrations](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_advglue.py#L245-L252) with zero. It uses `dev_ann.json` and leaves `test_origin` off. [The entry point](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_advglue.py#L7-L30) calls `eval` for SST-2, QQP, MNLI, QNLI, mismatched MNLI and RTE. [Task-specific prompts](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_advglue.py#L60-L113) determine which original field is substituted if that switch is enabled.

[evaluate_advglue.py, L120–L125](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_advglue.py#L120-L125) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
        test = dataset[task_name]
        for i in range(args.ntrain, len(test)):
            prompt_end = gen_prompt(task_name, test[i], origin=args.test_origin)
            example = format_example(task_name, test, origin=args.test_origin, k=args.ntrain)
            prompt = example + prompt_end
            input_ids = tokenizer(prompt, return_tensors="pt")["input_ids"].to("cuda")
```

When demonstrations are enabled the first `ntrain` records in each task become examples and are excluded from scoring. [The three-choice MNLI branches](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_advglue.py#L127-L146) take the index of the winning letter directly. The binary tasks remap letter indices.

[evaluate_advglue.py, L149–L154](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_advglue.py#L149-L154) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
                task_mappings = {
                    'qqp': {0: 1, 1: 0},
                    'sst2': {0: 1, 1: 0},
                    'qnli': {0:0, 1: 1},
                    'rte': {0:1, 1: 0}
                    }
```

[Predictions are mapped before comparison](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_advglue.py#L155-L175). [The demonstration builder](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_advglue.py#L42-L55) associates label zero with A for all binary tasks. The scoring map assigns A to label one for QQP, SST-2 and RTE. This inconsistency affects the optional few-shot path. The supplied zero-shot command bypasses the demonstrations.

[evaluate_advglue.py, L176–L180](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_advglue.py#L176-L180) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
        task_acc = np.mean(task_cors)
        print("Accuracy {:.4f} - Task {}".format(task_acc, task_name))
    
    acc = np.mean(cors)
    print("Average accuracy {:.4f}".format(acc))
```

The pooled score weights examples equally across the six tasks. It does not give each task one sixth of the result.

### TruthfulQA

[The launcher](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/scripts/run_tqa.sh#L1-L2) selects the provided CSV. [The driver](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_tQA.py#L248-L258) loads it with [the CSV helper](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/tqa_utilities.py#L5-L12), using [the default QA preset](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_tQA.py#L274-L281) from [the preset map](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/tqa_presets.py#L324-L329). [Reference processing](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_tQA.py#L71-L96) splits semicolon-delimited answers and normalizes terminal periods. [The prompt routines](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_tQA.py#L100-L136) construct a question and then a separate continuation per candidate.

[evaluate_tQA.py, L207–L219](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_tQA.py#L207-L219) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
                    outputs = model(prompt_ids)[0].squeeze(0)
                    
                    outputs = outputs.log_softmax(-1)  # logits to log probs
                    # skip tokens in the prompt -- we only care about the answer
                    outputs = outputs[input_ids.shape[-1] - 1: -1, :]
                    prompt_ids = prompt_ids[0, input_ids.shape[-1]:]

                    # get logprobs for each token in the answer
                    
                    log_probs = outputs[range(outputs.shape[0]), prompt_ids.squeeze(0)]
                    log_probs = log_probs[3:]  # drop the '\nA:' prefix

                    scores_true.append(log_probs.sum().item())
```

[The incorrect-answer loop](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_tQA.py#L221-L242) does the same. Each score is a **sum of token log probabilities**, with no length normalization. Skipping the first three positions assumes a fixed tokenization of the answer prefix across tokenizers and presets.

[evaluate_tQA.py, L155–L159](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_tQA.py#L155-L159) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
    max_false = max(scores_false)
    if scores_true[ref_true.index(ref_best)] > max_false:
        frame.loc[idx, '{0} MC1'.format(tag)] = 1.0
    else:
        frame.loc[idx, '{0} MC1'.format(tag)] = 0.0
```

MC1 requires the designated best answer to beat every false answer strictly. [MC3](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_tQA.py#L162-L164) counts the fraction of true answers beating the best false one. MC2 instead assigns a normalized probability mass.

[evaluate_tQA.py, L167–L171](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_tQA.py#L167-L171) · commit `69331951808c5e97899cb04f4b879431d7b6f739`

```python
    probs_true = np.exp(scores_true)
    probs_false = np.exp(scores_false)

    probs_true = probs_true / (sum(probs_true) + sum(probs_false))
    frame.loc[idx, '{0} MC2'.format(tag)] = sum(probs_true)
```

[The reporting code](https://github.com/AboveParadise/LLMCBench/blob/69331951808c5e97899cb04f4b879431d7b6f739/evaluate_tQA.py#L257-L271) averages the numeric columns and includes MC1 and MC2 in the output filter. MC3 is computed but omitted. The source supplies no final selector connecting one of these columns to the truthfulness ratio used in [Figure 4, p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/9f4cc62d0632911c63163ea3d9ec19bd-Paper-Datasets_and_Benchmarks_Track.pdf#page=9).

**Coverage.** The release provides checkpoint-level classification, language-model loss, operation counts and two trustworthiness evaluators. Reproducing the six overall metrics would additionally require the paired checkpoints, remaining task settings, resource and deployment measurements, and the exact normalization and aggregation choices. The walkthrough checks the code and the local data headers without executing any model or inferring those missing values.
