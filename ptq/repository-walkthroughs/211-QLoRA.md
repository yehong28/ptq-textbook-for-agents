# 211 · QLoRA: Efficient Finetuning of Quantized LLMs

[NeurIPS 2023 manuscript](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf) · [Local manuscript text](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf) · [artidoro/qlora at `7f4e95a68dc076bea9b3a413d2b512eca6d004e5`](https://github.com/artidoro/qlora/tree/7f4e95a68dc076bea9b3a413d2b512eca6d004e5)

## What is fitted and what must stay available

[Equation 3, p. 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=3) adds a low-rank update to a pretrained projection. [Equations 5–6, p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=5) replace the first projection by one reconstructed from four-bit weights and compressed scales. With token rows the computation can be written as $Y=X\widehat W+sXL_1L_2$. The scalar $s$ of Eq. 3 can be absorbed into one factor. The base is frozen. Its decoded value still matters to earlier layers. If $G$ is the output gradient, the input gradient contains $G\widehat W^\top$ in addition to the adapter contribution. Freezing the base therefore removes a weight update while retaining the need to propagate through its projection.

The concrete example is the Guanaco 7B training script. It selects the Llama 7B base and a separate output directory ([scripts/finetune_guanaco_7b.sh L1–8](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/scripts/finetune_guanaco_7b.sh#L1-L8)).

[scripts/finetune_guanaco_7b.sh L21–31](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/scripts/finetune_guanaco_7b.sh#L21-L31)

```bash
    --lora_r 64 \
    --lora_alpha 16 \
    --lora_modules all \
    --double_quant \
    --quant_type nf4 \
    --bf16 \
    --bits 4 \
    --warmup_ratio 0.03 \
    --lr_scheduler_type constant \
    --gradient_checkpointing \
    --dataset oasst1 \
```

The flags specify several independent choices. The base storage width, the codebook, the compression of scales and the arithmetic type can be varied independently. The launcher also requests activation checkpointing. Its memory effect concerns saved intermediate values, separately from the representation of frozen weights and optimizer state.

## Reconstructing the base from the paper

[Section 2, p. 3](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=3) splits a flattened tensor into contiguous blocks and normalizes each by its own constant. A single large entry can influence all the codes in its block without setting the scale for the entire matrix. For a four-bit normal codebook, [§3, Eq. 4, p. 4](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=4) constructs levels from quantiles of a standard normal distribution and rescales them into the normalized interval. The construction combines two sides with a shared zero. Taking eight entries on one side and nine on the other, then removing the duplicate zero, gives sixteen levels including an exact zero. These levels are nonuniform. Clipping and rounding to equally spaced signed integers would implement a different codebook.

For double quantization the first-level constants are themselves a tensor. The paper subtracts their mean before the second quantization to use both signs, encodes them with eight-bit floats and retains a second-level full-precision scale per 256 first-level constants ([pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=4)). The decoder reconstructs the constants first and then uses them to decode the four-bit blocks.

For $64\times256=16{,}384$ weights, the primary codes occupy 8,192 bytes. Storing 256 single-precision constants directly takes 1,024 more. With compressed constants, 256 one-byte values and one four-byte scale take 260 bytes. This gives $4+8/64+32/(64\cdot256)=4.126953125$ bits per weight under the paper's accounting. It excludes the amortized centering offset, partial blocks, model metadata, adapters and training state. The 764-byte difference concerns the scales for this full group.

## What the repository passes to the loader

[qlora.py L307–315](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L307-L315)

```python
    if args.full_finetune: assert args.bits in [16, 32]

    print(f'loading base model {args.model_name_or_path}...')
    compute_dtype = (torch.float16 if args.fp16 else (torch.bfloat16 if args.bf16 else torch.float32))
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        cache_dir=args.cache_dir,
        load_in_4bit=args.bits == 4,
        load_in_8bit=args.bits == 8,
```

[qlora.py L318–327](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L318-L327)

```python
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=args.bits == 4,
            load_in_8bit=args.bits == 8,
            llm_int8_threshold=6.0,
            llm_int8_has_fp16_weight=False,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=args.double_quant,
            bnb_4bit_quant_type=args.quant_type,
        ),
        torch_dtype=(torch.float32 if args.fp16 else (torch.bfloat16 if args.bf16 else torch.float32)),
```

The guard excludes full finetuning at four bits. With the chosen BF16 flag, the quantized linear compute type and the general loader dtype both resolve to bfloat16. The two expressions would differ in the FP16 branch. The separate `llm_int8_threshold` field supplies no four-bit block length.

The code asks bitsandbytes and Transformers for NF4 and nested scales. The project's requirements pin bitsandbytes 0.40.0, Transformers 4.31.0, PEFT 0.4.0 and Accelerate 0.21.0 ([requirements.txt L1–4](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/requirements.txt#L1-L4)). This loader does not construct the levels, calculate the two block sizes or implement the CUDA decoder locally. The paper establishes the intended construction and the call establishes which library mode the authors request. The precise library lookup table, scale encoding and kernel arithmetic remain outside this checkout-level verification.

## How the trainable modules are selected

The non-full path delegates preparation of the base model to the low-bit training helper and forwards the checkpointing setting ([qlora.py L376–377](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L376-L377)). On a fresh run, the repository itself selects the target names.

[qlora.py L248–254](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L248-L254)

```python
def find_all_linear_names(args, model):
    cls = bnb.nn.Linear4bit if args.bits == 4 else (bnb.nn.Linear8bitLt if args.bits == 8 else torch.nn.Linear)
    lora_module_names = set()
    for name, module in model.named_modules():
        if isinstance(module, cls):
            names = name.split('.')
            lora_module_names.add(names[0] if len(names) == 1 else names[-1])
```

[qlora.py L257–259](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L257-L259)

```python
    if 'lm_head' in lora_module_names: # needed for 16-bit
        lora_module_names.remove('lm_head')
    return list(lora_module_names)
```

The launcher includes `--lora_modules all`. The parser allows remaining strings and binds them separately at [qlora.py L688–697](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L688-L697). The operative target list comes from the traversal above. It takes the terminal names of four-bit linear modules, deduplicates them across the network and excludes `lm_head`. Repeated projections with matching suffixes can therefore receive adapters throughout the stack. An embedding or an ordinary full-precision linear module does not enter this discovery step merely because it has a weight.

[qlora.py L384–394](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L384-L394)

```python
            print(f'adding LoRA modules...')
            modules = find_all_linear_names(args, model)
            config = LoraConfig(
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                target_modules=modules,
                lora_dropout=args.lora_dropout,
                bias="none",
                task_type="CAUSAL_LM",
            )
            model = get_peft_model(model, config)
```

This run sets rank 64, alpha 16 and dropout 0.1 ([scripts/finetune_guanaco_7b.sh L21–22](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/scripts/finetune_guanaco_7b.sh#L21-L22), [scripts/finetune_guanaco_7b.sh L38–42](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/scripts/finetune_guanaco_7b.sh#L38-L42)). The PEFT configuration excludes bias updates. The precise adapter scaling implementation resides in that dependency. For a square projection of width 4,096 the two rank-64 factors contain $2\times4096\times64=524{,}288$ parameters. This is the count for one target, before multiplying by the number and shapes of discovered projections.

[qlora.py L396–405](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L396-L405)

```python
    for name, module in model.named_modules():
        if isinstance(module, LoraLayer):
            if args.bf16:
                module = module.to(torch.bfloat16)
        if 'norm' in name:
            module = module.to(torch.float32)
        if 'lm_head' in name or 'embed_tokens' in name:
            if hasattr(module, 'weight'):
                if args.bf16 and module.weight.dtype == torch.float32:
                    module = module.to(torch.bfloat16)
```

Normalization modules are cast to FP32. LoRA layers use BF16, and the head or embedding is cast to BF16 if its weight was FP32. These choices make the distinction between storage, multiplication and accumulation important. The reporting function at [qlora.py L413–422](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L413-L422) counts parameters with gradients and then divides that total by two in four-bit mode. For the example pair alone that adjustment would report 262,144. It changes the printed count without changing the optimizer's parameter list.

## Which tokens train the adapter?

[Section 5.1, p. 7](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=7) distinguishes response-only fitting from fitting full selected conversations. This recipe is particularly easy to misread because `train_on_source` defaults to false ([qlora.py L133–135](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L133-L135)). The script obtains a preprocessed Guanaco dataset at [qlora.py L587–588](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L587-L588). Selection of the top response in the original conversation tree is upstream of this loader.

[qlora.py L621–625](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L621-L625)

```python
        elif dataset_format == 'oasst1' or (dataset_format is None and args.dataset == 'oasst1'):
            dataset = dataset.map(lambda x: {
                'input': '',
                'output': x['text'],
            })
```

Both the human and assistant turns in the supplied text consequently reside in the target field. The collator prefixes the empty source with the start token, appends the end token to the target and tokenizes them separately with truncation ([qlora.py L457–471](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L457-L471)). The launcher's lengths are 16 for the source and 512 for the target ([scripts/finetune_guanaco_7b.sh L31–36](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/scripts/finetune_guanaco_7b.sh#L31-L36)). A long conversation can lose its suffix, including the appended terminator.

[qlora.py L479–486](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L479-L486)

```python
            if not self.predict_with_generate:
                input_ids.append(torch.tensor(tokenized_source + tokenized_target))
                if not self.train_on_source:
                    labels.append(
                        torch.tensor([IGNORE_INDEX for _ in range(len(tokenized_source))] + copy.deepcopy(tokenized_target))
                    )
                else:
                    labels.append(torch.tensor(copy.deepcopy(tokenized_source + tokenized_target)))
```

The ignore index is −100 ([qlora.py L75–75](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L75-L75)). Padding uses the same ignore value in the labels and the pad token in the input IDs ([qlora.py L489–495](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L489-L495)). The loss mask therefore excludes the constructed source prefix while retaining the human instructions embedded in the target. A dataset that supplied instructions in the input field would yield a genuinely different objective under the same flag. Length grouping uses string lengths before collation ([qlora.py L653–664](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L653-L664)).

## Optimizer, checkpoint and inference

The training defaults select `paged_adamw_32bit` ([qlora.py L197–203](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L197-L203)). [Section 3, p. 5](https://proceedings.neurips.cc/paper_files/paper/2023/file/1feb87871436031bdc0f2beaa62a049b-Paper-Conference.pdf#page=5) describes moving optimizer pages through unified memory under pressure. Selecting a paged optimizer establishes the requested policy. It cannot establish how many pages move during a particular run. The launcher asks for one example per device, 16 accumulation steps and 1,875 updates ([scripts/finetune_guanaco_7b.sh L34–40](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/scripts/finetune_guanaco_7b.sh#L34-L40)). That corresponds to 30,000 example positions per device under full accumulation. The training driver disables generation caching and passes the data and arguments to the trainer ([qlora.py L700–721](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L700-L721)).

[qlora.py L265–275](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L265-L275)

```python
        if state.best_model_checkpoint is not None:
            checkpoint_folder = os.path.join(state.best_model_checkpoint, "adapter_model")
        else:
            checkpoint_folder = os.path.join(args.output_dir, f"{PREFIX_CHECKPOINT_DIR}-{state.global_step}")

        peft_model_path = os.path.join(checkpoint_folder, "adapter_model")
        kwargs["model"].save_pretrained(peft_model_path)

        pytorch_model_path = os.path.join(checkpoint_folder, "pytorch_model.bin")
        if os.path.exists(pytorch_model_path):
            os.remove(pytorch_model_path)
```

On a normal save the adapter directory is nested under the step checkpoint. If a best checkpoint is already recorded, the branch above appends `adapter_model` twice. The reload path chooses the highest numbered checkpoint ([qlora.py L674–685](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L674-L685)) and appends that component once.

[qlora.py L379–383](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L379-L383)

```python
    if not args.full_finetune:
        if checkpoint_dir is not None:
            print("Loading adapters from checkpoint.")
            model = PeftModel.from_pretrained(model, join(checkpoint_dir, 'adapter_model'), is_trainable=True)
        else:
```

The end callback touches a completion marker before its final save ([qlora.py L281–287](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L281-L287)). The driver prints a message when the marker exists, then continues loading. The training call makes the scope of resumption explicit.

[qlora.py L801–803](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/qlora.py#L801-L803)

```python
        # Note: `resume_from_checkpoint` not supported for adapter checkpoints by HF.
        # Currently adapter checkpoint is reloaded as expected but optimizer/scheduler states are not.
        train_result = trainer.train()
```

Reloading trained factors can start another optimization phase without restoring the previous Adam moments or scheduler position. For inference the example chooses a separately named base and adapter ([examples/guanaco_generate.py L30–35](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/examples/guanaco_generate.py#L30-L35)), rebuilds the base with matching four-bit settings and attaches the adapter.

[examples/guanaco_generate.py L44–54](https://github.com/artidoro/qlora/blob/7f4e95a68dc076bea9b3a413d2b512eca6d004e5/examples/guanaco_generate.py#L44-L54)

```python
    load_in_4bit=True,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type='nf4',
    )
)

model = PeftModel.from_pretrained(model, adapter_path)
model.eval()
```

This path still needs both artifacts. The checkpoint callback has saved the adaptation, and the base loader supplies the low-bit projection through which that adaptation was learned.
