# 127 · Soft Prompt Recovers Compressed LLMs, Transferably

[ICML 2024 manuscript](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xu24s/xu24s.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xu24s/xu24s.pdf) · [zirui-ray-liu/compress-then-prompt at `f15c3345a1fa2dac170a6c9f0d84842cf051eb0c`](https://github.com/zirui-ray-liu/compress-then-prompt/tree/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c)

A frozen compressed model can still pass gradients to a short learned prefix. [§§4.1–4.2, p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xu24s/xu24s.pdf#page=5) define the trainable tensor $E$ with $k$ rows, each as wide as a token embedding. [Eq. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xu24s/xu24s.pdf#page=5) conditions the prediction of $x_1$ on that shared prefix and $x_0$. There are three distinct artifacts in the release, a reconstructed compressed model, a prompt checkpoint and a model assembled for evaluation. The validation denominator matters for comparing different prefix lengths.

## 1. Recover the compressed model first

[§§3.1 and 5.2](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xu24s/xu24s.pdf#page=5) consider both pruning and quantization. This trace follows the Llama-7B three-bit C4 command, leaving the SparseGPT command at [README.md L21–23](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/README.md#L21-L23) as a separate producer.

[README.md L17–19](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/README.md#L17-L19)

```bash
# For GPTQ
cd gptq
python llama.py decapoda-research/llama-7b-hf c4 --wbits 3 --true-sequential --act-order --new-eval --save --save_dir $SAVE_DIR
```

The GPTQ driver defaults to full rows with asymmetric grids and damping 0.01 ([gptq/llama.py L239–258](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/gptq/llama.py#L239-L258)). The flags activate four consecutive sets within each decoder block. Inputs are collected again between sets, allowing earlier projection changes to affect later calibrations ([gptq/llama.py L78–109](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/gptq/llama.py#L78-L109)).

[gptq/llama.py L68–74](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/gptq/llama.py#L68-L74)

```python
        if args.true_sequential:
            sequential = [
                ['self_attn.k_proj', 'self_attn.v_proj', 'self_attn.q_proj'],
                ['self_attn.o_proj'],
                ['mlp.up_proj', 'mlp.gate_proj'],
                ['mlp.down_proj']
            ]
```

The solver takes the activation-order permutation, rounds and propagates the error, inverts that permutation and copies reconstructed weights back into the existing parameter dtype ([gptq/gptq.py L61–91](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/gptq/gptq.py#L61-L91), [gptq/gptq.py L107–128](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/gptq/gptq.py#L107-L128), [gptq/gptq.py L140–146](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/gptq/gptq.py#L140-L146)). The driver evaluates before writing a pretrained directory ([gptq/llama.py L296–317](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/gptq/llama.py#L296-L317)). In particular, `args.model` includes a slash. The resulting path below `SAVE_DIR` is `decapoda-research/llama-7b-hf_3bit`. The prompt trainer expects that model directory, including the child path.

## 2. Resolve the launcher's missing argument

[§5.1–5.2, p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xu24s/xu24s.pdf#page=5) use 1,024 text positions and 100 prompt rows. The README's second step names `scripts/gptq` ([README.md L26–31](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/README.md#L26-L31)). The supplied file is `scripts/gptq.sh`. It takes one device and a model directory and supplies the rest of the training options ([scripts/gptq.sh L1–19](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/scripts/gptq.sh#L1-L19)).

[scripts/gptq.sh L8–15](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/scripts/gptq.sh#L8-L15)

```bash
CUDA_VISIBLE_DEVICES=$1 python soft_prompt_learning.py \
    --model_name_or_path $2 \
    --model ${model} \
    --dataset ${dataset} \
    --eval_every_steps 100 \
    --seqlen 1024 \
    --soft_token_num ${soft_token_num} \
    --prompt_lr ${lr} \
```

[soft_prompt_learning.py L38–41](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L38-L41)

```python
parser.add_argument("--seqlen", type=int, default=1024)
parser.add_argument("--root", type=str, required=True)
parser.add_argument("--per_device_train_batch_size", type=int, default=4)
parser.add_argument("--per_device_eval_batch_size", type=int, default=8)
```

The shell command omits the required `--root`. Argument parsing runs before checkpoint loading, and the output path joins the root with the relative run directory ([soft_prompt_learning.py L148–169](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L148-L169)). A source-based reconstruction of the single-device command from the repository root is the following. It also makes the nested model location explicit.

    python soft_prompt_learning.py --root . --model_name_or_path "$SAVE_DIR/decapoda-research/llama-7b-hf_3bit" --model decapoda-research/llama-7b-hf --dataset c4 --eval_every_steps 100 --seqlen 1024 --soft_token_num 100 --prompt_lr 0.001 --max_steps 30000 --optimizer adamw --output_dir ./gptq/adamw_lr0.001_steps30000_token100/c4 --per_device_train_batch_size 2

This resolves the argument issue. There is a second interruption at saving, described in §6 below.

## 3. Initialize and insert the prompt

The model identifier selects the Llama wrapper and tokenizer, while the model path supplies the actual compressed parameters. The wrapper loads a BF16 model and disables gradients on its base before attaching the prompt ([soft_prompt_learning.py L182–190](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L182-L190), [prompt/model_llama.py L83–108](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/prompt/model_llama.py#L83-L108)). The subsequent freeze pass enables only parameter names containing `soft_prompt` ([soft_prompt_learning.py L44–55](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L44-L55)). The optimizer narrows this further to exactly `soft_prompt.weight` and explicitly gives that group zero decay ([soft_prompt_learning.py L269–275](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L269-L275)).

**Initialization.** [§4.2, p. 5](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xu24s/xu24s.pdf#page=5) specifies random rows from the vocabulary. The implementation uses `store_false` for `--init_from_vocab`, and the launch script omits it ([soft_prompt_learning.py L28–35](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L28-L35)). The active branch clones the **first** 100 rows in order. No indices are sampled. Supplying that flag instead selects a random tensor of fixed shape $(2,10)$, incompatible with the advertised Llama width and prompt length.

[prompt/model_llama.py L133–142](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/prompt/model_llama.py#L133-L142)

```python
        self.n_tokens = n_tokens
        if initialize_from_vocab:
            init_prompt_value = self.model.embed_tokens.weight[:n_tokens].clone().detach()
        else:
            init_prompt_value = torch.FloatTensor(2, 10).uniform_(
                -random_range, random_range
            )
        self.soft_prompt = nn.Embedding(n_tokens, self.config.hidden_size)
        # Initialize weight
        self.soft_prompt.weight = nn.parameter.Parameter(init_prompt_value)
```

**Conditioning.** The prompt rows are repeated down the batch dimension and prepended in embedding space. A batch of two 1,024-token sequences becomes two 1,124-position sequences. The same prompt parameter receives gradients through both copies.

[prompt/model_llama.py L151–156](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/prompt/model_llama.py#L151-L156)

```python
        # [batch_size, n_tokens, n_embd]
        learned_embeds = self.soft_prompt.weight.repeat(inputs_embeds.size(0), 1, 1)

        inputs_embeds = torch.cat([learned_embeds, inputs_embeds], dim=1)

        return inputs_embeds
```

The wrapper passes `inputs_embeds` to the base model, with an extended attention mask when supplied ([prompt/model_llama.py L26–44](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/prompt/model_llama.py#L26-L44), [prompt/model_llama.py L173–182](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/prompt/model_llama.py#L173-L182)). The training loop supplies token IDs only, then computes the loss separately from the returned logits ([soft_prompt_learning.py L325–335](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L325-L335)). No new discrete vocabulary rows need to be decoded.

## 4. Count the target tokens in Eq. 1

The C4 branch loads the first English train and validation shards and takes 5,000 and 1,100 records respectively ([soft_prompt_learning.py L239–245](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L239-L245), [soft_prompt_learning.py L258–261](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L258-L261)). The dataset joins text with spaces, tokenizes the concatenation and truncates training to complete batches and validation to complete sequences. Each dataset item is a non-overlapping 1,024-token slice ([prompt/datautils.py L20–43](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/prompt/datautils.py#L20-L43)). Prompt insertion therefore occurs at chunk boundaries, including boundaries inside documents.

The helper prepends $k$ ignored labels set to −100 ([prompt/model_llama.py L159–170](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/prompt/model_llama.py#L159-L170)). The next line of reasoning is easiest to see with two prompt positions and three text tokens $(a,b,c)$.

[soft_prompt_learning.py L90–94](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L90-L94)

```python
    padded_input_tokens = model._extend_labels(inputs_ids)
    labels = padded_input_tokens[..., 1:].contiguous()
    input_tokens = padded_input_tokens[..., :-1].contiguous()
    labels[input_tokens<0] = -100
    return labels
```

| Quantity | Positions in order |
|---|---|
| Padded labels | −100, −100, a, b, c |
| Prediction sites | −100, −100, a, b |
| Shifted labels before the extra mask | −100, a, b, c |
| Final targets | −100, −100, b, c |

The final prefix position could predict $a$, but the test on the **input** ID discards that target. This matches the sum beginning at $t=1$ in [Eq. 1](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xu24s/xu24s.pdf#page=5). With $T$ text tokens the model produces $T+k-1$ shifted positions and $T-1$ useful target losses.

[soft_prompt_learning.py L76–83](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L76-L83)

```python
def loss_func(logits, inputs_ids, model, loss_fct):
    labels = prepare_input_and_label(model, inputs_ids)
    logits = logits[..., :-1, :].contiguous()
    batch_size, seq_len, vocab_size = logits.shape
    loss = loss_fct(logits.view(-1, logits.size(-1)), labels.view(-1))
    loss = loss.view(batch_size, -1).sum(dim=-1) # TODO support more objectives
    loss = loss.mean()
    return loss
```

The loss function uses unreduced cross entropy ([soft_prompt_learning.py L307–310](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L307-L310)), sums positions and averages examples. For fixed-length examples this is $T-1$ times a mean over valid text targets. The script chooses AdamW with learning rate 0.001 and 500 warmup steps before linear decay ([scripts/gptq.sh L5–19](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/scripts/gptq.sh#L5-L19), [soft_prompt_learning.py L28–35](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L28-L35), [soft_prompt_learning.py L289–293](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L289-L293)). It clips gradient norm at one and steps the optimizer and scheduler on every batch ([soft_prompt_learning.py L333–356](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L333-L356)). The stopping test uses `>` after updating, allowing the counter to reach 30,001 if enough batches are available ([soft_prompt_learning.py L379–387](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L379-L387)).

## 5. The logged perplexity has a length-dependent denominator

Training-time validation computes unreduced cross entropy with the same mask. The ignored sites contribute zeros. The implementation then averages **all** shifted positions for each sequence.

[soft_prompt_learning.py L135–137](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L135-L137)

```python
        shift_logits = output.logits[:, :-1, :]
        loss = loss_fct(shift_logits.reshape(-1, shift_logits.shape[-1]), labels.view(-1))
        neg_log_likelihood = loss.float().reshape(bs, -1).mean(dim=-1) * seqlen
```

[soft_prompt_learning.py L142–144](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L142-L144)

```python
        nlls.append(nll)
    nlls = torch.hstack(nlls).view(-1)
    ppl = torch.exp(nlls.sum() / (nlls.numel() * seqlen))
```

Multiplication by the text length and division by that length cancel. For $N$ equal-length examples and total valid negative log likelihood $S$, the reported value is $\exp(S/[N(T+k-1)])$. Normalizing by the valid targets gives $\exp(S/[N(T-1)])$. The standalone evaluator makes the same choice ([evaluate_llama.py L25–34](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/evaluate_llama.py#L25-L34), [evaluate_llama.py L43–60](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/evaluate_llama.py#L43-L60), [evaluate_llama.py L120–124](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/evaluate_llama.py#L120-L124)).

**Independent arithmetic.** Holding the valid-token losses fixed at $\log 10$, the no-prefix result is 10. With 100 prompt positions and 1,024 text tokens, the reported value becomes $10^{1023/1123}$, approximately 8.15. This transformation is monotonic at one fixed length. It can nevertheless favor a longer prompt in comparisons with an unprompted baseline. This is a consequence of the released evaluator. The numbers used to generate the paper's tables were not independently recovered.

## 6. Save and transfer

The driver checks validation every 100 steps and accepts ties. On the scripted single-device branch, an unconditional debugger call precedes the write ([soft_prompt_learning.py L361–376](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L361-L376)). An unattended run can stop there before producing the first best checkpoint.

[soft_prompt_learning.py L372–375](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/soft_prompt_learning.py#L372-L375)

```python
                        import ipdb; ipdb.set_trace()
                        torch.save({"model": prompt_model.soft_prompt.state_dict(), 
                                    "optimizer": optimizer.state_dict(),
                                    },f"{ROOT}/{args.output_dir}/best.pth")
```

The object under `model` is the prompt state dictionary. The separate method `set_soft_prompt_embeds` expects an entire embedding module with a `num_embeddings` attribute ([prompt/model_llama.py L111–124](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/prompt/model_llama.py#L111-L124)). The evaluation script follows the matching state-dictionary path instead.

[evaluate_llama.py L90–96](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/evaluate_llama.py#L90-L96)

```python
if args.ckpt is not None:
    state_dicts = torch.load(args.ckpt)
    soft_prompt_state_dict = state_dicts['model']
    model.soft_prompt.load_state_dict(soft_prompt_state_dict)
model.seqlen = model.config.max_position_embeddings
model.seqlen = 1024
model.cuda()
```

[§4.3 and §5.3, pp. 5 and 7](https://raw.githubusercontent.com/mlresearch/v235/main/assets/xu24s/xu24s.pdf#page=7) motivate transfer across datasets and compressed models. Evaluation can change `--dataset` or the compressed `--model-name-or-path` while holding `--ckpt` fixed ([evaluate_llama.py L12–22](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/evaluate_llama.py#L12-L22), [evaluate_llama.py L72–85](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/evaluate_llama.py#L72-L85), [evaluate_llama.py L99–120](https://github.com/zirui-ray-liu/compress-then-prompt/blob/f15c3345a1fa2dac170a6c9f0d84842cf051eb0c/evaluate_llama.py#L99-L120)). The supplied evaluator defaults to 50 prefix rows. For this checkpoint `--ntoken 100` is needed to construct a matching parameter shape. The destination must also have the matching hidden width. Transfer preserves the selected prompt tensor while evaluating it against a separately supplied backbone. No training, debugger session, external model download, transfer run or benchmark was executed.
