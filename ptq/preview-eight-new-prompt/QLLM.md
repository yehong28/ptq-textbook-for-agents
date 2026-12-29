# QLLM | Adaptive channel reassembly and low-rank error correction

Jing Liu, Ruihao Gong, Xiuying Wei, Zhiwei Dong, Jianfei Cai and Bohan Zhuang. *QLLM: Accurate and Efficient Low-Bitwidth Quantization for Large Language Models*, ICLR 2024. [Main text, pp. 1–9](https://arxiv.org/pdf/2310.08041v3) · [OpenReview FIplmUWdm3](https://openreview.net/forum?id=FIplmUWdm3) · [ModelTC/QLLM](https://github.com/ModelTC/QLLM/tree/653a329e4a5bf17b9296854617e093b7d45643b9).

**Objective.** Given a pretrained LLaMA, its tokenizer, calibration sequences and two bit widths, reduce the activation range seen by each token’s quantizer while keeping projection widths fixed. Each large channel contributes through several smaller copies. Other channels share slots to make room. Local output error selects the split threshold. The quantized model then learns corrections against the end of each four-block window. The release produces a modified floating-point model with quantization in its forward pass and two dictionaries for replay.

**Reading order.** [Inputs](#inputs) → [Quantizer](#quantizer) → [Teacher pass](#teacher-pass) → [Threshold search](#threshold-search) → [Installing the map](#installing-the-map) → [Preparing the fit](#preparing-the-fit) → [Student forward](#student-forward) → [Fitting and folding](#fitting-and-folding) → [Inference and reload](#inference-and-reload). Search once per site, fit once per window, and fit the final normalization once per model.

**Notation.** Tokens occupy rows. The paper’s $W_p\in\mathbb R^{C\times O}$ is stored as $W=W_p^\top$ with $O$ output rows and $C$ input columns. Thus §3, Eq. (1), $y_j=\sum_i x_i(W_p)_{ij}$, is $XW^\top$ in code. $X$ usually has shape $[B,L,C]$. $Q_b$ below denotes the release’s round, clamp and dequantize operation. $Q,K,V$ in attention denote projected states. Channel indices start at zero. $k$ counts extra columns, $r$ is adapter rank, and the matching routines also use the argument name `r` for $k$.

**Evidence.** All code blocks are contiguous excerpts from local HEAD `653a329e4a5bf17b9296854617e093b7d45643b9` in `ptq/codebases/git-clones/ModelTC/QLLM/653a329e4a5bf17b9296854617e093b7d45643b9`. The script traced throughout is LLaMA-2-7B W4A4, the case used in the earlier preview. Step 2 gives the other release settings. Algorithm 1, detailed matching pseudocode and runtime pseudocode are outside the main body. Only §§1–6 supply paper claims. Unnumbered formulas and implementation choices are identified where they occur.

## Inputs

### 1. Select the trained LLaMA path

**Main body** · §§4.1–4.2 and §5, pp. 7–8, put gradient-free reassembly before low-rank reconstruction. The main body names LLaMA-1 and LLaMA-2 and gives no command-line interface.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`scripts/llama-2-7b/w4a4.sh` L1–18](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/scripts/llama-2-7b/w4a4.sh#L1-L18)

```bash
SAVE_PATH=save_path
python main.py --model model_path \
--wbits 4 \
--abits 4 \
--eval_ppl \
--use_lora \
--output_dir ${SAVE_PATH} \
--lr 1e-4 \
--num_layer 4 \
--epochs 10 \
--plot_act_max \
--channel_ratio 0.2 \
--plot_num_additional_channels \
--calibrate_bs 1 \
--num_gpu 1 \
--nsamples 128 \
--tasks piqa,arc_easy,arc_challenge,boolq,hellaswag,winogrande \
--batch_size 1
```

[`main.py` L19–30](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L19-L30)

```python
net_choices = [
    "llama-7b",
    "llama-13b",
    "llama-30b",
    "llama-65b",
    "llama2-7b",
    "llama2-13b",
    "llama2-70b",
    "Llama-2-7b-chat",
    "Llama-2-13b-chat",
    "llava-llama-2-13b-chat-lightning-preview",
]
```

[`main.py` L120–125](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L120-L125)

```python
    parser.add_argument(
        "--no_train",
        action="store_true",
        help="do not train model weights or lora weight.",
    )
    parser.add_argument("--channel_ratio", type=float, default=0.1)
```

[`main.py` L164–169](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L164-L169)

```python
    args.net = args.model.split("/")[-1]
    assert args.net in net_choices
    args.model_family = args.net.split("-")[0]
    lm = LMClass(args, logger)
    lm.seqlen = args.seq_len
    lm.model.eval()
```

[`main.py` L229–237](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L229-L237)

```python
    if args.no_train:
        qllm_without_train(
            lm,
            args,
            dataloader,
            logger,
        )
    else:
        qllm(lm, args, dataloader, logger)
```

The scripts supply `--use_lora` and omit `--no_train`. That selects `qllm`. The alternate `qllm_without_train` is outside these recipes. The model and output locations are placeholders. A path whose last slash-delimited component is `llama2-7b` passes the check for this case. Literal `model_path` fails it. The README’s W4A8 example points at a W4A4 filename (README.md, lines 37–41). The numerical flags decide the precision.

**Comparison · Match.** The script enables both stages. A real checkpoint with a recognized basename is an external input.

### 2. Resolve the bit widths and learning rate

**Main body** · §5, “Quantization settings” and “Implementation details,” gives W4A4, W4A8 and W6A6, learning rate $5\times10^{-4}$ for most runs and $10^{-4}$ for LLaMA-2-70B, rank four, four blocks, ten epochs and minibatches of one.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`scripts/llama-7b/w4a4.sh` L2–8](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/scripts/llama-7b/w4a4.sh#L2-L8)

```bash
python main.py --model model_path \
--wbits 4 \
--abits 4 \
--eval_ppl \
--use_lora \
--output_dir ${SAVE_PATH} \
--lr 5e-4 \
```

[`scripts/llama-2-7b/w4a8.sh` L2–8](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/scripts/llama-2-7b/w4a8.sh#L2-L8)

```bash
python main.py --model model_path \
--wbits 4 \
--abits 8 \
--eval_ppl \
--use_lora \
--output_dir ${SAVE_PATH} \
--lr 1e-4 \
```

[`scripts/llama-2-7b/w6a6.sh` L2–8](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/scripts/llama-2-7b/w6a6.sh#L2-L8)

```bash
python main.py --model model_path \
--wbits 6 \
--abits 6 \
--eval_ppl \
--use_lora \
--output_dir ${SAVE_PATH} \
--lr 5e-4 \
```

[`scripts/llama-2-13b/w6a6.sh` L2–8](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/scripts/llama-2-13b/w6a6.sh#L2-L8)

```bash
python main.py --model model_path \
--wbits 6 \
--abits 6 \
--eval_ppl \
--use_lora \
--output_dir ${SAVE_PATH} \
--lr 1e-4 \
```

[`scripts/llama-2-70b/w4a4.sh` L2–8](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/scripts/llama-2-70b/w4a4.sh#L2-L8)

```bash
python main.py --model model_path \
--wbits 4 \
--abits 4 \
--eval_ppl \
--use_lora \
--output_dir ${SAVE_PATH} \
--lr 1e-4 \
```

[`main.py` L71–76](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L71-L76)

```python
    parser.add_argument("--wbits", type=int, default=4)
    parser.add_argument("--abits", type=int, default=4)
    parser.add_argument("--group_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--wd", type=float, default=0)
    parser.add_argument("--epochs", type=int, default=10)
```

[`main.py` L92–98](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L92-L98)

```python
    parser.add_argument("--use_lora", action="store_true")
    parser.add_argument("--r", type=int, default=4)
    parser.add_argument("--num_layer", type=int, default=1)
    parser.add_argument(
        "--lr_scheduler_type",
        type=SchedulerType,
        default="linear",
```

[`main.py` L131–139](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L131-L139)

```python
    parser.add_argument("--resume_reassembly", type=str, default=None)
    parser.add_argument("--resume_lora", type=str, default=None)
    parser.add_argument("--calibrate_bs", type=int, default=4, help="batch size.")
    parser.add_argument("--seq_len", type=int, default=2048)
    parser.add_argument(
        "--learn_ln_no_bias",
        action="store_true",
        help="whether to use shift.",
    )
```

Across all 21 files, lines 3–4 and 8 determine the following settings. Each row is a directory under `scripts/` and each column names its shell file. Entries are learning rates. All share the fitting flags in step 1, including `channel_ratio=0.2` and `calibrate_bs=1`. The scripts override the bare parser’s one-layer, 0.1-ratio, four-sequence defaults.

| Directory | `w4a4.sh` | `w4a8.sh` | `w6a6.sh` |
|---|---:|---:|---:|
| `llama-7b` | 5e-4 | 5e-4 | 5e-4 |
| `llama-13b` | 5e-4 | 5e-4 | 5e-4 |
| `llama-30b` | 5e-4 | 5e-4 | 5e-4 |
| `llama-65b` | 5e-4 | 5e-4 | 5e-4 |
| `llama-2-7b` | 1e-4 | 1e-4 | 5e-4 |
| `llama-2-13b` | 5e-4 | 5e-4 | 1e-4 |
| `llama-2-70b` | 1e-4 | 1e-4 | 1e-4 |

**Comparison · Partial match.** Both values occur as described. The smaller rate also applies to 7B W4A4 and W4A8 and to 13B W6A6 in the LLaMA-2 family. It changes the update size from the first step.

### 3. Seed the run and load the model

**Main body** · §5 identifies the model families. The main body leaves the random seed, tokenizer mode, initialization device, attention implementation and floating storage dtype unspecified.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`main.py` L17](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L17)

```python
torch.backends.cudnn.benchmark = True
```

[`main.py` L65–67](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L65-L67)

```python
    parser.add_argument(
        "--seed", type=int, default=2, help="Seed for sampling the calibration data."
    )
```

[`main.py` L140–150](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L140-L150)

```python
    parser.add_argument(
        "--use_fp16",
        action="store_true",
        help="whether to use fp 16",
    )

    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed(args.seed)
```

[`models/LMClass.py` L51–59](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/LMClass.py#L51-L59)

```python
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = args.model
        self.batch_size_per_gpu = args.batch_size

        self.model_config = args.model
        config = AutoConfig.from_pretrained(args.model, attn_implementation="eager")
        self.tokenizer = AutoTokenizer.from_pretrained(
            args.model, use_fast=False, legacy=False
        )
```

[`models/LMClass.py` L67–75](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/LMClass.py#L67-L75)

```python
        else:
            self.model = AutoModelForCausalLM.from_pretrained(
                args.model,
                config=config,
                device_map="cpu",
                torch_dtype=torch.bfloat16,
            )
        self.seqlen = self.model.config.max_position_embeddings
        self.model.eval()
```

[`pyproject.toml` L22–24](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/pyproject.toml#L22-L24)

```toml
    "accelerate", "sentencepiece", "tokenizers>=0.12.1",
    "torch>=2.0.0", "torchvision", 
    "transformers==4.37.2", 
```

The selected scripts leave `--use_fp16` off. The weights start on CPU in BF16. CUDA is selected when available. The slow model tokenizer uses `legacy=False`. These seeds precede model loading and embedding resize, which can affect the random stream later consumed by adapter initialization and permutations. The driver does not enforce deterministic kernels.

**Comparison · Release choice.** A teacher with quantization switched off still uses finite-precision checkpoint arithmetic.

### 4. Update special tokens and vocabulary rows

**Main body** · §5 does not discuss vocabulary changes or initialization of new embedding and output rows.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`models/LMClass.py` L11–14](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/LMClass.py#L11-L14)

```python
DEFAULT_PAD_TOKEN = "[PAD]"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_BOS_TOKEN = "<s>"
DEFAULT_UNK_TOKEN = "<unk>"
```

[`models/LMClass.py` L77–95](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/LMClass.py#L77-L95)

```python
        special_tokens_dict = dict()
        if (
            self.tokenizer.pad_token is None
            or self.tokenizer.pad_token != DEFAULT_PAD_TOKEN
        ):
            special_tokens_dict["pad_token"] = DEFAULT_PAD_TOKEN
        if self.tokenizer.eos_token is None:
            special_tokens_dict["eos_token"] = DEFAULT_EOS_TOKEN
        if self.tokenizer.bos_token is None:
            special_tokens_dict["bos_token"] = DEFAULT_BOS_TOKEN
        if self.tokenizer.unk_token is None:
            special_tokens_dict["unk_token"] = DEFAULT_UNK_TOKEN

        smart_tokenizer_and_embedding_resize(
            special_tokens_dict=special_tokens_dict,
            tokenizer=self.tokenizer,
            model=self.model,
        )
        self.vocab_size = self.tokenizer.vocab_size
```

[`models/LMClass.py` L26–41](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/LMClass.py#L26-L41)

```python
    num_new_tokens = tokenizer.add_special_tokens(special_tokens_dict)

    if num_new_tokens > 0:
        model.resize_token_embeddings(len(tokenizer))
        input_embeddings = model.get_input_embeddings().weight.data
        output_embeddings = model.get_output_embeddings().weight.data

        input_embeddings_avg = input_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True
        )
        output_embeddings_avg = output_embeddings[:-num_new_tokens].mean(
            dim=0, keepdim=True
        )

        input_embeddings[-num_new_tokens:] = input_embeddings_avg
        output_embeddings[-num_new_tokens:] = output_embeddings_avg
```

Request `[PAD]` even when a different pad token exists. Fill only missing EOS, BOS and unknown tokens. When the tokenizer reports additions, resize to `len(tokenizer)`. Broadcast the mean of the old input rows into every added input row and the separate mean of the old output rows into every added head row.

**Comparison · Release choice.** A new output row can change the logit vector’s length and the probability denominator even when no calibration example contains that token.

### 5. Build or reuse the ordered calibration set

**Main body** · §5, “Implementation details,” uses 128 random WikiText2 sequences of length 2,048. The main body does not give the tokenization, window boundaries, sampling seed or cache key.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`main.py` L38–43](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L38-L43)

```python
    parser.add_argument(
        "--cache_dir",
        default="./cache",
        type=str,
        help="cache dir of dataset, leading to faster debug",
    )
```

[`main.py` L54–64](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L54-L64)

```python
    parser.add_argument(
        "--calib_dataset",
        type=str,
        default="wikitext2",
        choices=["wikitext2", "ptb", "c4", "mix", "pile"],
        help="Where to extract calibration data from.",
    )
    parser.add_argument(
        "--nsamples", type=int, default=128, help="Number of calibration data samples."
    )
    parser.add_argument("--batch_size", type=int, default=1, help="batch size.")
```

[`main.py` L174–186](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L174-L186)

```python
    cache_dataloader = f"{args.cache_dir}/dataloader_{args.model_family}_{args.calib_dataset}_{args.nsamples}_{args.seq_len}.cache"
    if os.path.exists(cache_dataloader):
        dataloader = torch.load(cache_dataloader)
        logger.info(f"load calibration from {cache_dataloader}")
    else:
        dataloader, _ = get_loaders(
            args.calib_dataset,
            nsamples=args.nsamples,
            seed=args.seed,
            model=args.model,
            seqlen=lm.seqlen,
        )
        torch.save(dataloader, cache_dataloader)
```

[`datautils.py` L192–194](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/datautils.py#L192-L194)

```python
def get_loaders(name, nsamples=128, seed=0, seqlen=2048, model=""):
    if "wikitext2" in name:
        return get_wikitext2(nsamples, seed, seqlen, model)
```

[`datautils.py` L39–58](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/datautils.py#L39-L58)

```python
def get_wikitext2(nsamples, seed, seqlen, model):
    print("get_wikitext2")
    print("load data from network")
    traindata = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")

    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=False)
    trainenc = tokenizer("\n\n".join(traindata["text"]), return_tensors="pt")
    testenc = tokenizer("\n\n".join(testdata["text"]), return_tensors="pt")

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc
```

On a miss, use the raw training split. A separate slow tokenizer loads without the explicit legacy override or the special-token edits in step 4. Join the entire text column with two line feeds between records and tokenize once with the tokenizer’s default special-token behavior. Reseed Python to 2 and draw with replacement. For stream length $N$, the inclusive start range is $[0,N-L-1]$, excluding start $N-L$. The masked labels are carried in the loader but never enter reconstruction. On a hit the serialized list and its order win. The default directory is `./cache` and the family key is the first hyphen-delimited field of the checkpoint basename. The key omits the seed, exact model path and tokenizer revision.

**Comparison · Match with added choices.** The sample count and length agree. Cache history can change both global extrema and the specific sequence used to rank candidates.

## Quantizer

### 6. Assign the grids and reduction axes

**Main body** · §3, Eq. (2), quantizes a tensor uniformly. §5 specifies per-channel weight grids and per-token activation grids. It exempts softmax probabilities from low-bit quantization.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`main.py` L77–85](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L77-L85)

```python
    parser.add_argument(
        "--symmetric", default=False, action="store_true", help="symmetric quantization"
    )
    parser.add_argument(
        "--a_dynamic_method", type=str, default="per_token", choices=["per_token"]
    )
    parser.add_argument(
        "--w_dynamic_method", type=str, default="per_channel", choices=["per_channel"]
    )
```

[`main.py` L188–222](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L188-L222)

```python
    args.weight_quant_params = {
        "n_bits": args.wbits,
        "per_channel_axes": [0],
        "symmetric": args.symmetric,
        "dynamic_method": args.w_dynamic_method,
        "group_size": args.group_size,
    }
    args.act_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": args.a_dynamic_method,
    }
    args.q_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": args.a_dynamic_method,
    }
    args.k_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": args.a_dynamic_method,
    }
    args.v_quant_params = {
        "n_bits": args.abits,
        "per_channel_axes": [],
        "symmetric": False,
        "dynamic_method": args.a_dynamic_method,
    }
    args.p_quant_params = {
        "n_bits": 16,
        "metric": "fix0to1",
    }
```

[`quantize/quantizer.py` L19–28](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/quantizer.py#L19-L28)

```python
        n_bits: int = 8,
        symmetric: bool = False,
        per_channel_axes=[],
        metric="minmax",
        dynamic=False,
        dynamic_method="per_cluster",
        group_size=None,
        shape=None,
        use_learnable_step_size=False,
        **kwargs
```

[`quantize/quantizer.py` L37–39](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/quantizer.py#L37-L39)

```python
        self.n_bits = n_bits
        self.qmin = 0
        self.qmax = 2 ** (n_bits) - 1
```

[`quantize/quantizer.py` L67–69](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/quantizer.py#L67-L69)

```python
        self.enable = True
        self.group_size = group_size
        self.is_init = False
```

[`quantize/quantizer.py` L101–110](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/quantizer.py#L101-L110)

```python
    def forward(self, x: torch.Tensor):
        if self.n_bits >= 16 or not self.enable:
            return x
        if self.metric == "fix0to1":
            return x.mul_(2**self.n_bits - 1).round_().div_(2**self.n_bits - 1)

        if self.dynamic_method == "per_token" or self.dynamic_method == "per_channel":
            self.per_token_dynamic_calibration(x)
        else:
            raise NotImplementedError()
```

[`quantize/quantizer.py` L127–129](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/quantizer.py#L127-L129)

```python
        reduce_shape = [-1]
        xmin = x.amin(reduce_shape, keepdim=True)
        xmax = x.amax(reduce_shape, keepdim=True)
```

Neither grouping nor symmetry nor learnable step sizes are enabled. Both dynamic methods recompute extrema on the last dimension on each call, irrespective of the `dynamic` field. For $W[O,C]$ the range belongs to one output row. For linear inputs $[B,L,C]$ it belongs to one token. For projected attention operands $[B,H,L,D]$ there is a separate grid for each batch, head and token over $D$. Probability bit width 16 returns the tensor before `fix0to1` could mutate it.

**Comparison · Match at the specified granularity.** The release fixes the precise axes and makes the probability operation an identity.

### 7. Compute scale and zero point in order

**Main body** · §3, Eq. (2), sets $u=2^b-1$, $\alpha=(x_{\max}-x_{\min})/u$ and $\beta=-\operatorname{round}(x_{\min}/\alpha)$. The main body gives no numerical bounds on these two parameters.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/quantizer.py` L6](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/quantizer.py#L6)

```python
CLIPMIN = 1e-5
```

[`quantize/quantizer.py` L141–153](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/quantizer.py#L141-L153)

```python
        else:
            range = xmax - xmin
            scale = range / (2**self.n_bits - 1)
            # self.scale = scale.clamp(min=CLIPMIN, max=1e4)
            if self.use_learnable_step_size:
                if not self.is_init:
                    del self.scale
                    self.register_parameter("scale", torch.nn.Parameter(scale))
                    self.is_init = True
            else:
                self.scale = scale
            zero_point = -(xmin) / (self.scale)
        self.round_zero_point = zero_point.clamp(min=-1e4, max=1e4).round()
```

[`quantize/quantizer.py` L112–115](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/quantizer.py#L112-L115)

```python
        x_dequant = self.fake_quant(
            x, self.scale.abs().clamp(min=CLIPMIN, max=1e4), self.round_zero_point
        )
        return x_dequant
```

Use the raw range-derived scale for $z=\operatorname{round}(\operatorname{clamp}(-x_{\min}/\alpha,-10^4,10^4))$. Only then take $s=\operatorname{clamp}(|\alpha|,10^{-5},10^4)$ for the data. The zero point can lie outside $[0,u]$. A four-bit row $[1,2]$ gives $z=-15$. An all-zero row produces $0/0$ before the scale floor and can propagate NaNs. There is no zero-row special case.

**Comparison · Match for ordinary ranges.** The two clamps and their order change extreme or degenerate rows.

### 8. Round, saturate and return floating operands

**Main body** · §3, Eq. (2), gives $X_q=\operatorname{clamp}(\operatorname{round}(X/\alpha)+\beta,0,u)$ with nearest-integer rounding. It ends at the codes. The main body specifies no gradient rule here.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/quantizer.py` L9–13](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/quantizer.py#L9-L13)

```python
def round_ste(x: torch.Tensor):
    """
    Implement Straight-Through Estimator for rounding operation.
    """
    return (x.round() - x).detach() + x
```

[`quantize/quantizer.py` L87–99](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/quantizer.py#L87-L99)

```python
        x_int = round_ste(x / scale)
        if round_zero_point is not None:
            x_int = x_int.add(round_zero_point)
        x_int = x_int.clamp(self.qmin, self.qmax)
        x_dequant = x_int
        if round_zero_point is not None:
            x_dequant = x_dequant.sub(round_zero_point)
        x_dequant = x_dequant.mul(scale)
        if self.group_size:
            x_dequant = x_dequant.reshape(dim1, dim2)
        if self.deficiency > 0:
            x_dequant = x_dequant[:, : -self.deficiency]
        return x_dequant
```

[`quantize/int_linear.py` L21–40](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/int_linear.py#L21-L40)

```python
        super().__init__()
        self.fwd_kwargs = dict()
        self.fwd_func = F.linear
        self.weight = org_module.weight
        if org_module.bias is not None:
            self.bias = org_module.bias
        else:
            self.bias = None
        # de-activate the quantized forward default
        self.use_weight_quant = False
        self.use_act_quant = False
        self.replace_weight_with_quantized = False
        self.is_weight_packed = False
        self.mem_packer = None
        # initialize quantizer
        self.weight_quantizer = UniformAffineQuantizer(
            **weight_quant_params, shape=org_module.weight.shape
        )
        if not disable_input_quant:
            self.act_quantizer = UniformAffineQuantizer(**act_quant_params)
```

[`quantize/int_linear.py` L44–45](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/int_linear.py#L44-L45)

```python
        self.disable_input_quant = disable_input_quant
        self.use_temporary_parameter = False
```

The value passed downstream is $(\operatorname{clamp}(\operatorname{round}(X/s)+z,0,u)-z)s$ in floating arithmetic. Preserve the exact detached subtraction and add-back shown above. PyTorch rounds halfway values to even. The normalized data round passes the identity derivative. Zero-point rounding is ordinary `round`, while the clamp and the live scale path through min and max retain their autograd behavior.

**Comparison · Match through the code clamp.** The return value is dequantized for floating operators. A direct integer matrix product on the unsigned codes would give a different output.

## Teacher pass

### 9. Capture decoder inputs and fork the two streams

**Main body** · §4.2 describes reconstruction against original block outputs and accounting for previous quantization error. The main body does not specify how to capture the first hidden states, masks or positions.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L200–210](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L200-L210)

```python
    model = lm.model
    dev = lm.device
    use_cache = model.config.use_cache
    model.config.use_cache = False
    is_llama = False
    if "llama" in args.model or "Llama" in args.model:
        is_llama = True
        layers = model.model.layers
        model.model.embed_tokens = model.model.embed_tokens.to(dev)
        model.model.norm = model.model.norm.to(dev)
        DecoderLayer = QLLMLlamaDecoderLayer
```

[`quantize/qllm.py` L214–219](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L214-L219)

```python
    layers[0] = layers[0].to(dev)
    dtype = next(iter(model.parameters())).dtype
    inps = torch.zeros(
        (args.nsamples, lm.seqlen, model.config.hidden_size), dtype=dtype, device=dev
    )
    cache = {"i": 0}
```

[`quantize/qllm.py` L222–246](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L222-L246)

```python
    class Catcher(nn.Module):
        def __init__(self, module):
            super().__init__()
            self.module = module
            self.is_llama = False

        def forward(self, inp, **kwargs):
            inps[cache["i"]] = inp
            cache["i"] += 1
            cache["attention_mask"] = kwargs["attention_mask"]
            if self.is_llama:
                cache["position_ids"] = kwargs["position_ids"]
            raise ValueError

    layers[0] = Catcher(layers[0])
    layers[0].is_llama = is_llama

    with torch.no_grad():
        for batch in dataloader:
            if cache["i"] >= args.nsamples:
                break
            try:
                model(batch[0].to(dev))
            except ValueError:
                pass
```

[`quantize/qllm.py` L249–253](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L249-L253)

```python
    layers[0] = layers[0].module
    layers[0] = layers[0].cpu()
    if "llama" in args.model or "Llama" in args.model:
        model.model.embed_tokens = model.model.embed_tokens.cpu()
        model.model.norm = model.model.norm.cpu()
```

[`quantize/qllm.py` L271–280](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L271-L280)

```python
    # same input of first layer for fp model and quant model
    quant_inps = inps
    fp_inps = copy.deepcopy(inps)  # take output of fp model as input

    attention_mask = cache["attention_mask"]
    loss_func = torch.nn.MSELoss()
    if is_llama:
        position_ids = cache["position_ids"]
    else:
        position_ids = None
```

Disable KV caching and intercept the input of block zero with a forward that deliberately raises `ValueError`. Each loader item supplies only its ID tensor. The driver catches any `ValueError` in this call. For the expected fixed-length batches, the buffer contains $[128,2048,d_{\rm model}]$ embeddings in the model dtype. Only the last mask and position IDs survive. Reuse them for every sample. The student owns the original buffer, and the teacher receives a deep copy.

**Comparison · Compatible.** Both streams start identically. Reusing one mask and position array assumes the same layout across samples.

### 10. Open the next four-block window

**Main body** · §4.2 reconstructs consecutive Attention–FFN blocks together and proceeds sequentially. §5 sets the window size to four.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L298–306](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L298-L306)

```python
    num_round = model.config.num_hidden_layers // args.num_layer
    for r in range(num_round):
        logger.info(f"=== Round {r} ===")
        logger.info(
            f"=== Start quantize layer{r * args.num_layer}-layer{(r + 1) * args.num_layer - 1} ==="
        )
        sub_layers = layers[r * args.num_layer : (r + 1) * args.num_layer]

        sub_layers = replace_qlayer(lm.model.config, sub_layers, args, DecoderLayer)
```

[`quantize/qllm.py` L310](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L310)

```python
        sub_layers = to_dev(sub_layers, dev)
```

[`train_utils.py` L118–123](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L118-L123)

```python
def replace_qlayer(config, sub_layers, args, DecoderLayer):
    for sub_layer_idx in range(len(sub_layers)):
        sub_layers[sub_layer_idx] = DecoderLayer(
            config, sub_layers[sub_layer_idx], args
        )
    return sub_layers
```

[`train_utils.py` L131–134](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L131-L134)

```python
def to_dev(sub_layers, dev):
    for sub_layer_idx in range(len(sub_layers)):
        sub_layers[sub_layer_idx] = sub_layers[sub_layer_idx].to(dev)
    return sub_layers
```

[`models/int_qllm_llama_layer.py` L72–91](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L72-L91)

```python
    def __init__(self, config: LlamaConfig, ori_layer, args):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.self_attn = QuantLlamaAttention(
            org_module=ori_layer.self_attn,
            config=config,
            args=args,
        )
        self.mlp = QLLMLlamaMLP(
            org_module=ori_layer.mlp,
            hidden_act=config.hidden_act,
            args=args,
        )
        self.input_layernorm = ori_layer.input_layernorm
        self.post_attention_layernorm = ori_layer.post_attention_layernorm

        self.input_layernorm_crm = CRModule(self.self_attn, args.channel_ratio)
        self.post_attention_layernorm_crm = CRModule(
            self.mlp.up_proj, args.channel_ratio, self.mlp.act_fn
        )
```

Use zero-based round $j$ and decoder slice $[4j,4j+4)$. Build fresh wrappers in index order before moving the group to the target device. They reuse the supplied normalization modules. Integer division gives no shorter final window if a model’s depth has a remainder. All subsequent teacher, search, fit and fold operations are local to this slice.

**Comparison · Match.** The release uses nonoverlapping groups and fixes the order and remainder behavior.

### 11. Create seven adapters with the original input widths

**Main body** · §4.2, unnumbered linear formula, adds two trainable factors to each projection. In paper orientation $A_p\in\mathbb R^{C\times r}$ and $B_p\in\mathbb R^{r\times O}$. §5 fixes $r=4$. Initialization and the multiplier are unspecified.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`models/int_llama_layer.py` L142–171](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_llama_layer.py#L142-L171)

```python
        self.rotary_emb = copy.deepcopy(org_module.rotary_emb)

        if args.use_lora:
            self.k_proj = LoRAQuantLinear(
                org_module.k_proj,
                args.weight_quant_params,
                args.act_quant_params,
                disable_input_quant=False,
                r=args.r,
            )
            self.v_proj = LoRAQuantLinear(
                org_module.v_proj,
                args.weight_quant_params,
                args.act_quant_params,
                disable_input_quant=False,
                r=args.r,
            )
            self.q_proj = LoRAQuantLinear(
                org_module.q_proj,
                args.weight_quant_params,
                args.act_quant_params,
                disable_input_quant=False,
                r=args.r,
            )
            self.o_proj = LoRAQuantLinear(
                org_module.o_proj,
                args.weight_quant_params,
                args.act_quant_params,
                r=args.r,
            )
```

[`models/int_qllm_llama_layer.py` L25–43](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L25-L43)

```python
        if args.use_lora:
            self.gate_proj = LoRAQuantLinear(
                org_module.gate_proj,
                args.weight_quant_params,
                args.act_quant_params,
                r=args.r,
            )
            self.down_proj = LoRAQuantLinear(
                org_module.down_proj,
                args.weight_quant_params,
                args.act_quant_params,
                r=args.r,
            )
            self.up_proj = LoRAQuantLinear(
                org_module.up_proj,
                args.weight_quant_params,
                args.act_quant_params,
                r=args.r,
            )
```

[`quantize/int_linear_lora.py` L24–26](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/int_linear_lora.py#L24-L26)

```python
        # Mark the weight as unmerged
        self.merged = False
        self.merge_weights = merge_weights
```

[`quantize/int_linear_lora.py` L40–55](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/int_linear_lora.py#L40-L55)

```python
        disable_input_quant=False,
        r=0,
        lora_alpha=1,
        lora_dropout=0.0,
        merge_weights=True,
    ):
        super().__init__(
            org_module, weight_quant_params, act_quant_params, disable_input_quant
        )
        LoRALayer.__init__(
            self,
            r=r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            merge_weights=merge_weights,
        )
```

[`quantize/int_linear_lora.py` L57–71](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/int_linear_lora.py#L57-L71)

```python
        if r > 0:
            out_features, in_features = self.weight.shape
            self.lora_A = nn.Parameter(self.weight.new_zeros((r, in_features)))
            self.lora_B = nn.Parameter(self.weight.new_zeros((out_features, r)))
            self.scaling = self.lora_alpha / r
            # Freezing the pre-trained weight matrix
            self.weight.requires_grad = False

        self.reset_lora_parameters()

    def reset_lora_parameters(self):
        if hasattr(self, "lora_A"):
            # initialize A the same way as the default for nn.Linear and B to zero
            nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
            nn.init.zeros_(self.lora_B)
```

Construct K, V, Q, O, gate, down and up in that order. This fixes which random draws initialize each factor. In PyTorch orientation $A\in\mathbb R^{4\times C}$ and $B\in\mathbb R^{O\times4}$. Both inherit the weight’s dtype and device. Kaiming-uniform with $a=\sqrt5$ gives initial bounds $\pm1/\sqrt C$ for $A$. Zero $B$ makes the initial correction zero. The code uses $\Delta=(BA)/4$, with dropout zero. The channel map later transforms the already initialized $A$.

**Comparison · Match in factorization.** The explicit $1/r$ affects optimization. Initializing new factors after reassembly would also change the training trajectory.

### 12. Place the three maps in the residual block

**Main body** · §5 applies reassembly before all projection layers except the attention output projection. §4.1.3 shares a reassembled input across Q, K and V. The main body does not give the LLaMA forward statements.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`models/int_qllm_llama_layer.py` L117–149](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L117-L149)

```python
        residual = hidden_states

        hidden_states = self.input_layernorm(hidden_states)
        hidden_states = self.input_layernorm_crm(hidden_states)

        # Self Attention
        hidden_states, self_attn_weights, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.post_attention_layernorm_crm(hidden_states)

        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)

        if output_attentions:
            outputs += (self_attn_weights,)

        if use_cache:
            outputs += (present_key_value,)

        return outputs
```

[`models/int_qllm_llama_layer.py` L58–68](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L58-L68)

```python
        self.act_fn = ACT2FN[hidden_act]
        self.down_proj_crm = CRModule(self.up_proj, args.channel_ratio)

    def forward(self, x):
        x1 = self.gate_proj(x)
        x1 = self.act_fn(x1)
        x2 = self.up_proj(x)
        x = x1 * x2
        x = self.down_proj_crm(x)
        x = self.down_proj(x)
        return x
```

[`reassembly/cr_module.py` L45–62](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L45-L62)

```python
    def __init__(self, layer, channel_ratio, act_fn=None):
        super().__init__()
        self.channel_ratio = channel_ratio
        self.outlier_channel_idx = None
        self.num_channels = 0
        self.num_additional_channels = 0

        # disassembly
        self.num_disassembly = None
        self.scaling_factors = None

        # assembly
        self.have_assembled = False
        self.src_idx = None
        self.dst_idx = None

        self.layer = layer
        self.act_fn = act_fn
```

For input $h$, the first norm and map feed attention, whose output projection precedes the first residual addition. Normalize the sum, apply the second map, then evaluate gate and up on that shared input. Multiply the configured activation of the gate (SiLU for standard LLaMA) by the up branch. Apply the third map to the product before down, then add the second residual. Each new map starts with no outlier indices and assembly disabled. For each of the two original RMSNorms, use the checkpoint gain and epsilon. Standard LLaMA computes $h/\sqrt{\operatorname{mean}_{-1}(h^2)+\epsilon}$ in FP32, casts the normalized value to the input dtype, and applies the gain. The release calls the imported model modules here.

**Comparison · Match.** Three maps cover six projections. The O projection still has an adapter and quantizers. All three maps act as identities on the initial teacher pass.

### 13. Record the window target before changing any channels

**Main body** · §4.2 uses the original final block output as the target for joint reconstruction. §4.1 calls the channel search gradient-free. The main body gives no hook timing or precision schedule.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L315–330](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L315-L330)

```python
        act_min_max_handlers = register_hook_for_act_min_max(sub_layers)
        act_handlers = register_hook_for_act(sub_layers, args)

        # obtain output of full-precision model
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                for j in range(args.nsamples):
                    fp_inps[j] = obtain_teacher_output(
                        sub_layers,
                        fp_inps[j].unsqueeze(0),
                        attention_mask,
                        position_ids,
                    )[0]

        free_hook(act_min_max_handlers + act_handlers)
        if args.resume_reassembly and r in qllm_cr_parameters:
```

[`quantize/qllm.py` L335–337](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L335-L337)

```python
        else:
            with torch.no_grad():
                perform_reassembly(sub_layers, attention_mask, position_ids)
```

[`train_utils.py` L83–96](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L83-L96)

```python
def obtain_teacher_output(sub_layers, inp, attention_mask, position_ids):
    for sub_layer_idx in range(len(sub_layers)):
        sub_layers[sub_layer_idx].set_quant_state(weight_quant=False, act_quant=False)
        if sub_layer_idx == 0:
            out = sub_layers[sub_layer_idx](
                inp, attention_mask=attention_mask, position_ids=position_ids
            )[0]
        else:
            out = sub_layers[sub_layer_idx](
                out,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )[0]
    return out
```

[`models/int_qllm_llama_layer.py` L308–316](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L308-L316)

```python
    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        # setting weight quantization here does not affect actual forward pass
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
        names = []
        for name, m in self.named_modules():
            if isinstance(m, (QuantLinear, LoRAQuantLinear, QuantMatMul)):
                names.append(name)
                m.set_quant_state(weight_quant, act_quant)
```

Install both kinds of hooks before the first sample. For each sequence, run all four wrappers with both quantization flags false under no-grad and BF16 autocast. The teacher uses the same residual and attention graph as the student, with unquantized operands, disabled adapter additions and no installed maps. Write the final hidden sequence back to the corresponding teacher slot. Remove the hooks before changing any site.

**Comparison · Match.** Every site in the window sees the original teacher prefix, including sites that will be processed after another map has been installed.

### 14. Separate the peak statistics from the matching features

**Main body** · §4.1.1 after Eq. (3) requires $\max |x_i|$ per channel. §4.1.3, Eq. (6), compares outputs over a sequence. §5 describes the calibration set but does not allocate different sample counts to these operations.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L84–94](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L84-L94)

```python
def register_hook_for_act_min_max(sub_layers):
    handlers = []
    for sub_layer_idx in range(len(sub_layers)):
        sub_layer = sub_layers[sub_layer_idx]
        for name, module in sub_layer.named_modules():
            if isinstance(module, (CRModule)):
                print(f"Register act min max hook for {name}")
                module.name = f"layer{sub_layer_idx}_{name}"
                handler = module.register_forward_hook(utils.layer_omax_hook)
                handlers.append(handler)
    return handlers
```

[`quantize/qllm.py` L97–108](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L97-L108)

```python
def register_hook_for_act(sub_layers, args):
    handlers = []
    for sub_layer_idx in range(len(sub_layers)):
        sub_layer = sub_layers[sub_layer_idx]
        for name, module in sub_layer.named_modules():
            if isinstance(module, CRModule):
                print(f"Register act hook for {name}")
                module.name = f"layer{sub_layer_idx}_{name}"
                module.bs = args.calibrate_bs
                handler = module.register_forward_hook(utils.layer_o_feature_hook)
                handlers.append(handler)
    return handlers
```

[`utils.py` L113–122](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/utils.py#L113-L122)

```python
def layer_omax_hook(m, i, o):
    name = m.name
    if not isinstance(o, torch.Tensor):
        return
    if o.ndim == 3:
        xmax = torch.amax(o, [0, 1])  # shape d
        xmin = torch.amin(o, [0, 1])  # shape d
    elif o.ndim == 2:
        xmax = torch.amax(o, [0])  # shape d
        xmin = torch.amin(o, [0])  # shape d
```

[`utils.py` L129–135](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/utils.py#L129-L135)

```python
    if name not in oc_maxmin_dict:
        oc_maxmin_dict[name] = (xmax.detach_(), xmin.detach_())
    else:
        oc_maxmin_dict[name] = (
            torch.max(oc_maxmin_dict[name][0], xmax).detach_(),
            torch.min(oc_maxmin_dict[name][1], xmin).detach_(),
        )
```

[`utils.py` L244–254](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/utils.py#L244-L254)

```python
def layer_o_feature_hook(m, i, o):
    name = m.name
    bs = m.bs
    if not isinstance(o, torch.Tensor):
        return

    if name not in oc_feat_dict:
        oc_feat_dict[name] = o.detach_()
    else:
        if oc_feat_dict[name].shape[0] < bs:
            oc_feat_dict[name] = torch.cat([oc_feat_dict[name], o], dim=0)
```

[`models/int_qllm_llama_layer.py` L255](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L255)

```python
        x_max = torch.maximum(x_min.abs(), x_max)
```

The names combine the within-window layer number with the module path. For three-dimensional outputs take extrema over batch and length, accumulate across all 128 calls, then set $m_i=\max(|\min x_i|,\max x_i)$. The second hook keeps the first output and only appends while its leading dimension is below `calibrate_bs`. With one sequence per call and limit one, matching and threshold MSE see exactly the first sequence. Reconstruction still sees all 128.

**Comparison · Match for the maximum.** The sample split is a release choice. A late extreme can require more copies without contributing any token to the candidate loss.

## Threshold search

### 15. Bind each captured input to a stack of weight rows

**Main body** · §4.1.3, Eq. (6), evaluates a common attention input against the three projection weights. §5 also specifies the projection coverage in the FFN. The main body leaves the fitting order and row layout open.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L111–118](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L111-L118)

```python
def perform_reassembly(sub_layers, attention_mask, position_ids):
    for sub_layer_idx in range(len(sub_layers)):
        sub_layer = sub_layers[sub_layer_idx]
        for name, module in sub_layer.named_modules():
            if isinstance(module, CRModule):
                name = module.name
                x_max, x_min = oc_maxmin_dict[name]
                x_feat = oc_feat_dict[name]
```

[`quantize/qllm.py` L128–153](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L128-L153)

```python
                elif "input_layernorm" in name:
                    sub_layer.input_layernorm_output_reassembly(
                        x_feat,
                        x_min,
                        x_max,
                        attention_mask,
                        position_ids,
                    )
                elif "post_attention_layernorm" in name:
                    sub_layer.post_attention_layernorm_output_reassembly(
                        x_feat,
                        x_min,
                        x_max,
                        attention_mask,
                        position_ids,
                    )
                elif "down_proj" in name:
                    if x_feat.ndim == 2:
                        x_feat = x_feat.unsqueeze(0)
                    sub_layer.fc1_output_reassembly(
                        x_feat,
                        x_min,
                        x_max,
                        attention_mask,
                        position_ids,
                    )
```

[`models/int_qllm_llama_layer.py` L252–264](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L252-L264)

```python
    def input_layernorm_output_reassembly(
        self, x, x_min, x_max, attention_mask, position_ids
    ):
        x_max = torch.maximum(x_min.abs(), x_max)
        self.output_reassembly(
            self.input_layernorm_crm,
            x,
            x_max,
            attention_mask,
            position_ids,
            [self.self_attn.q_proj, self.self_attn.k_proj, self.self_attn.v_proj],
            function="qkv",
        )
```

[`models/int_qllm_llama_layer.py` L272–284](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L272-L284)

```python
    def post_attention_layernorm_output_reassembly(
        self, x, x_min, x_max, attention_mask, position_ids
    ):
        x_max = torch.maximum(x_min.abs(), x_max)
        self.output_reassembly(
            self.post_attention_layernorm_crm,
            x,
            x_max,
            attention_mask,
            position_ids,
            [self.mlp.gate_proj, self.mlp.up_proj],
            function="post_attn_norm",
        )
```

[`models/int_qllm_llama_layer.py` L291–301](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L291-L301)

```python
    def fc1_output_reassembly(self, x, x_min, x_max, attention_mask, position_ids):
        x_max = torch.maximum(x_min.abs(), x_max)
        self.output_reassembly(
            self.mlp.down_proj_crm,
            x,
            x_max,
            attention_mask,
            position_ids,
            [self.mlp.down_proj],
            function="fc1",
        )
```

[`reassembly/cr_module.py` L70–77](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L70-L77)

```python
    def combine_fc_weight(self, fcs):
        fc_weight = []
        if not isinstance(fcs, list):
            fcs = [fcs]
        for fc in fcs:
            fc_weight.append(fc.weight)
        fc_weight = torch.cat(fc_weight, dim=0)
        return fc_weight
```

Within each decoder, `named_modules()` encounters the MLP’s down map before the two top-level norm maps because the MLP was registered first. Search down, then Q/K/V, then gate/up, each on its already captured teacher features. Concatenate the participating matrices vertically. The joint Q/K/V stack is ordered Q, K, V even though the constructor created K first. The FFN stack is gate then up. Down uses its own weight. All rows in a stack share the same input-channel map.

**Comparison · Match for the shared inputs.** Stacking also determines which output rows contribute to one pair score.

### 16. Define a split and the required number of merges

**Main body** · §4.1.1, Eq. (3), replaces $x_iw_i$ by $\sum_{a=1}^{T_i}(x_i/T_i)w_i$ with $T_i=\lceil m_i/\theta\rceil$ and ordinary channels left at one. §4.1.2 removes $T_i-1$ channels for one split.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`reassembly/cr_module.py` L64–68](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L64-L68)

```python
    def find_outlier_channels(self, x_max, th):
        num_disassembly = torch.ceil(x_max / th)
        num_disassembly = torch.clamp(num_disassembly, min=1.0)
        scaling_factors = 1.0 / num_disassembly
        return num_disassembly, scaling_factors
```

[`reassembly/cr_module.py` L182–183](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L182-L183)

```python
            num_disassembly, scaling_factors = self.find_outlier_channels(x_max, th)
            num_additional_channels = num_disassembly.int().sum().item() - num_channels
```

[`reassembly/cr_module.py` L457–466](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L457-L466)

```python
    def disassemble_x(self, x, num_disassembly, scaling_factors):
        if x.ndim == 2:
            x = x.unsqueeze(0)
        B, N, C = x.shape
        x = x.view(B * N, C)
        x = torch.repeat_interleave(x, num_disassembly.int(), dim=1)
        x = x * scaling_factors.unsqueeze(0)
        C = x.shape[1]
        x = x.view(B, N, C)
        return x
```

[`reassembly/cr_module.py` L491–495](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L491-L495)

```python
    def split_weight(self, num_disassembly, weight):
        split_weight = torch.repeat_interleave(
            weight.data, num_disassembly.int(), dim=1
        )
        return split_weight
```

For positive $\theta$, clamp counts below one to one. The intermediate width is $C+k$, where $k=\sum_i T_i-C$. Repeat along input columns, keep each group adjacent, and multiply each activation copy by its repeated reciprocal. Each copied weight stays unscaled. For $m_i=60$ and $\theta=16$, four 15s with the original column reproduce the contribution of 60 in exact arithmetic. Counts and reciprocals start in the extrema tensor’s precision. Only repeat counts and the count sum are cast to integers here.

**Comparison · Match.** Splitting preserves the dense product algebraically. Finite-precision reciprocals and subsequent quantization can change it.

### 17. Initialize the descending threshold grid

**Main body** · §4.1.3, Eq. (6), minimizes a local output discrepancy by grid search. The main body does not specify the grid, stopping rule or channel budget. It refers to Algorithm 1 in the appendix.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`reassembly/cr_module.py` L154–177](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L154-L177)

```python
    def find_threshold(
        self, x, x_max, attention_mask, position_ids, fcs, function="fc1"
    ):
        num_channels = x_max.numel()
        channelmax_max = x_max.max().item()
        channelmax_min = x_max.min().item()

        th = channelmax_max
        step_num = max(100, int(channelmax_max / 0.5))
        step = (channelmax_max - channelmax_min) / (step_num)
        previous_num_additional_channels = 0

        channel_constraint = int(num_channels * self.channel_ratio)

        weight = self.combine_fc_weight(fcs)

        min_loss = 100000
        best_th = channelmax_max
        best_num_additional_channels = 0
        losses = []
        cnt = 0

        scores = self.get_channels_distance_with_weight(x, weight)
        B, N, C = x.shape
```

[`reassembly/cr_module.py` L180–189](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L180-L189)

```python
        while th >= channelmax_min and cnt < step_num:
            # find outlier channels
            num_disassembly, scaling_factors = self.find_outlier_channels(x_max, th)
            num_additional_channels = num_disassembly.int().sum().item() - num_channels

            if num_additional_channels > channel_constraint:
                break

            # if the num_additional_channels does not change, continue search
            if num_additional_channels != previous_num_additional_channels:
```

[`reassembly/cr_module.py` L242–244](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L242-L244)

```python
                previous_num_additional_channels = num_additional_channels
            cnt += 1
            th -= step
```

Let $M=\max_i m_i$, $a=\min_i m_i$, $N=\max(100,\lfloor M/0.5\rfloor)$. Start at $M$ with decrement $(M-a)/N$, at most $N$ iterations, and the additional guard $\theta\ge a$. Use repeated subtraction of Python scalars, with the extrema obtained by `.item()`. The counts themselves come from tensor arithmetic. The search runs under no-grad outside the teacher autocast context. The lower endpoint is normally excluded. Precompute scores on the original columns. Break at $k>\lfloor0.2C\rfloor$. Score only a change from the previous count, initially zero. A skipped iteration still consumes one grid point. The incumbent starts at loss 100000 with threshold $M$.

**Comparison · Match for grid search.** The unchanged model is an unscored fallback. A feasible nonzero split can win even if doing nothing would have lower error.

### 18. Score even-to-odd channel pairs

**Main body** · §4.1.2, Eqs. (4)–(5), averages two activations and sums the weights. For output $o$ the squared discrepancy is

$$
D_p(i,j)=\left\|\frac{x_i(w_{oi}-w_{oj})+x_j(w_{oj}-w_{oi})}{2}\right\|_2^2
=\tfrac14\|x_i-x_j\|_2^2(w_{oi}-w_{oj})^2 .
$$

The main body calls for a roughly balanced bipartition. It does not prescribe this implementation’s reduction across outputs.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`reassembly/cr_module.py` L94–100](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L94-L100)

```python
    def get_channels_distance_with_weight(self, x, fc_weight):
        B, N, C = x.shape
        x = x.view(B * N, C)

        x = x.float()
        scores = bipartite_soft_matching_x_w_scores(x, fc_weight)
        return scores
```

[`reassembly/cr_module.py` L19–23](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L19-L23)

```python
        # xa, xb shape: [B * N, C/2]
        xa, xb = x[..., ::2], x[..., 1::2]
        # wa, wb shape: [cout, C/2]
        wa, wb = w[..., ::2], w[..., 1::2]
        xa_c, xb_c = xa.shape[1], xb.shape[1]
```

[`reassembly/cr_module.py` L31–41](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L31-L41)

```python
        xdist = torch.cdist(xa.t(), xb.t(), p=2.0)
        scores_a = torch.zeros(xa_c, xb_c, device=x.device)
        scores_b = torch.zeros(xa_c, xb_c, device=x.device)
        scores_fast = torch.zeros(xa_c, xb_c, device=x.device)
        for i in range(xb_c):
            scores_a[i, :] = (wa[:, i].unsqueeze(1) * xdist[i]).sum(0)
        for j in range(xb_c):
            scores_b[:, j] = (wb[:, j].unsqueeze(1) * (xdist[:, j])).sum(0)
        scores_fast = (scores_a + scores_b).pow(2)
        scores = scores_fast
    return scores
```

Flatten batch and token axes and cast features to FP32. Even columns form the source set and odd columns the destination set. For a complete row, in exact arithmetic the code computes

$$
d_{ij}=\|X_{:i}-X_{:j}\|_2,\qquad
S_{ij}=\left(\sum_o W_{oi}d_{ij}+\sum_o W_{oj}d_{ij}\right)^2 .
$$

The loops multiply each column by the distance before summing over the entire stack of outputs. Squaring comes after both sums. For one token $x=(4,1,12,1)$ and one row $w=(2,2,7,-2)$, Eq. (5) scores $0\to1$ at 0 and $0\to3$ at 36. The code scores those edges at 144 and 0. With one merge the release chooses $0\to3$.

**Comparison · Different.** A weight sum replaces a difference and allows cancellation across outputs. Opposite columns can receive a zero score even when their merge changes the output.

### 19. Protect future copies and select source rows

**Main body** · §4.1.2 after Eq. (5) requests the most similar cross-set pairs and excludes disassembled outliers. The main body does not specify the edge-selection routine or how destination collisions are handled.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`reassembly/cr_module.py` L191–197](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L191-L197)

```python
                masked_scores = self.get_masked_score(scores, num_disassembly)

                # find similar channels
                src_idx, dst_idx, _ = self.find_similar_channels_with_scores(
                    masked_scores,
                    num_additional_channels,
                )
```

[`reassembly/cr_module.py` L102–116](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L102-L116)

```python
    def get_masked_score(self, scores, num_disassembly):
        split_mask = num_disassembly > 1.0
        split_mask_a = split_mask[::2]
        split_index_a = split_mask_a.nonzero().squeeze()

        split_mask_b = split_mask[1::2]
        split_index_b = split_mask_b.nonzero().squeeze()

        masked_score = scores.index_fill(
            dim=0, index=split_index_a, value=torch.finfo(scores.dtype).max
        )
        masked_score = masked_score.index_fill(
            dim=1, index=split_index_b, value=torch.finfo(scores.dtype).max
        )
        return masked_score
```

[`reassembly/cr_module.py` L79–92](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L79-L92)

```python
    def find_similar_channels_with_scores(self, scores, r):
        # node max, node_idx shape: [C/2], index of b
        # Draw one edge from each token in A to its most similar token in B.
        node_min, node_idx = scores.min(dim=-1)
        # edge_idx shape: [C/2]
        # Keep the r most similar edges. index of a
        edge_idx = node_min.argsort(dim=-1, descending=False)

        # unm_idx shape: [C/2 -r]
        # unm_idx = edge_idx[r:]  # Unassembled Channels
        # src_idx shape: [r]
        src_idx = edge_idx[:r]  # Assembled Channels
        dst_idx = node_idx[src_idx]
        return src_idx, dst_idx, scores[src_idx, dst_idx]
```

For this threshold only, fill rows or columns whose original channel has $T_i>1$ with the largest finite score dtype value. Both `index_fill` calls return new tensors, preserving the original table. Find the minimum over destinations in each row, sort the row minima ascending, and take the first $k$ source rows with their chosen destinations. Tied row minima use the first minimizing destination. The sort does not request stable ordering across sources. A destination can receive several sources. Stored indices count within each parity set.

**Comparison · Match for protected bipartite matching.** The release selects distinct sources with reusable destinations. A one-to-one assignment or globally sorting all edges can produce another map.

### 20. Reduce activation groups and restore survivor order

**Main body** · §4.1.2, Eq. (4), replaces $x_i,x_j$ by $(x_i+x_j)/2$. The main body does not give the formula for multiple incoming edges or the physical order of surviving coordinates.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`reassembly/cr_module.py` L468–489](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L468-L489)

```python
    def assemble_x(self, x, src_idx, dst_idx, num_merged_channels, size=None):
        B, N, C = x.shape
        if size is None:
            size = torch.ones_like(x[0, 0])
            size = size.view(1, 1, C)

        x = assembly(
            x * size,
            src_idx,
            dst_idx,
            num_merged_channels,
            mode="sum",
        )
        size = assembly(
            size,
            src_idx,
            dst_idx,
            num_merged_channels,
            mode="sum",
        )
        x = x / size
        return x
```

[`assembly/ca_module.py` L89–97](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/assembly/ca_module.py#L89-L97)

```python
def assembly(x, src_idx, dst_idx, r, mode="mean") -> torch.Tensor:
    # shape of src dst: [B, N, C]
    B, N, C = x.shape

    ori_src_idx = torch.arange(0, C, 2, device=x.device)
    ori_dst_idx = torch.arange(1, C, 2, device=x.device)
    src, dst = x[..., ori_src_idx], x[..., ori_dst_idx]
    src_C = src.shape[-1]
    dst_C = dst.shape[-1]
```

[`assembly/ca_module.py` L100–119](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/assembly/ca_module.py#L100-L119)

```python
    channel_mask = torch.ones(C, device=x.device, dtype=x.dtype)
    m_idx = ori_src_idx[src_idx]
    channel_mask[m_idx] = 0.0

    n, t1, c = src.shape
    sub_src = src.gather(dim=-1, index=src_idx.expand(n, t1, r))
    dst = dst.scatter_reduce(-1, dst_idx.expand(n, t1, r), sub_src, reduce=mode)
    src = src.view(B, N, src_C, 1)
    dst = dst.view(B, N, dst_C, 1)
    if src_C == dst_C:
        assembled_x = torch.cat([src, dst], dim=-1).view(B, N, C)
    else:
        assembled_x = torch.cat([src[..., :-1, :], dst], dim=-1).view(
            B, N, src_C + dst_C - 1
        )
        assembled_x = torch.cat(
            [assembled_x, src[..., -1, :].reshape(B, N, 1)], dim=-1
        ).view(B, N, src_C + dst_C)
    assembled_x = assembled_x.index_select(-1, (channel_mask != 0).nonzero().squeeze())
    return assembled_x
```

The caller requests sum reduction for both the data and a vector of ones. Destination entries participate in each sum. For source set $I_j$ pointing to $j$, the retained value is $(x_j+\sum_{i\in I_j}x_i)/(1+|I_j|)$. The implementation interleaves even and odd entries again, appends the final even entry when width is odd, then removes selected sources in original index order. Thus a destination with two incoming edges gets one three-way mean.

**Comparison · Match for a pair.** The simultaneous reduction defines the collision rule. Repeated pairwise averaging would assign unequal weights.

### 21. Build each trial by merging before splitting

**Main body** · §§4.1.1–4.1.3, Eqs. (3)–(6), describe disassembly followed by assembly and evaluate reassembled operands. The main body gives no separate construction order for trial tensors.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`reassembly/cr_module.py` L199–225](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L199-L225)

```python
                # assemble x
                assembled_x = self.assemble_x(
                    x, src_idx, dst_idx, num_additional_channels
                )
                # assemble weight
                assembled_weight = self.assemble_weight(src_idx, dst_idx, weight)
                # assemble num_disassembly
                assembled_num_disassembly = self.assemble_vector(
                    num_disassembly, src_idx, dst_idx, num_additional_channels
                )
                # assemble scaling factor
                assembled_scaling_factors = self.assemble_vector(
                    scaling_factors, src_idx, dst_idx, num_additional_channels
                )

                # split x
                split_x = self.disassemble_x(
                    assembled_x,
                    assembled_num_disassembly,
                    assembled_scaling_factors.repeat_interleave(
                        assembled_num_disassembly.int()
                    ),
                )
                # split weight
                splited_weight = self.split_weight(
                    assembled_num_disassembly, assembled_weight
                )
```

[`reassembly/cr_module.py` L497–522](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L497-L522)

```python
    def assemble_weight(self, src_idx, dst_idx, weight):
        cout, cin = weight.shape
        dev = weight.device
        dtype = weight.dtype
        ori_src_idx = torch.arange(0, cin, 2, device=dev)
        ori_dst_idx = torch.arange(1, cin, 2, device=dev)
        src_idx_ = ori_src_idx[src_idx]
        dst_idx_ = ori_dst_idx[dst_idx]
        r = src_idx_.nelement()

        channel_mask = torch.ones(cin, device=dev, dtype=dtype)
        channel_mask[src_idx_] = 0.0

        src_weight = weight.gather(dim=-1, index=src_idx_.expand(cout, r))
        assembled_weight = weight.data.scatter_reduce(
            dim=-1, index=dst_idx_.expand(cout, r), src=src_weight, reduce="sum"
        )
        assembled_weight.data = assembled_weight.data.index_select(
            -1, (channel_mask != 0).nonzero().squeeze()
        )
        return assembled_weight

    def assemble_vector(self, vector, src_idx, dst_idx, num_merged_channels):
        C = vector.shape[0]
        vector = vector.reshape(1, 1, C)
        return self.assemble_x(vector, src_idx, dst_idx, num_merged_channels).squeeze()
```

Convert local indices $s,t$ back to original columns $2s,2t+1$. Sum source weights into destinations with the existing destination included, then drop sources using the same keep mask. The trial uses out-of-place `scatter_reduce`, so the next candidate still starts with the original weight. Apply the activation mean to the count and reciprocal vectors as well. Eligible merged entries all have count and reciprocal one. Expand the survivors with the split operators of step 16. The resulting trial has width $C$.

**Comparison · Different order.** For fixed eligible pairs the two transformations agree algebraically. Choosing pairs on the unexpanded parity partition can give a different set of edges from the installed map.

### 22. Quantize the trial and choose the comparison tensor

**Main body** · §4.1.3 defines $\widetilde Q=\operatorname{quant}(\widehat X)\operatorname{quant}(\widehat W_Q)$ and analogously $\widetilde K,\widetilde V$. Eq. (6) prints

$$
\underset{\theta}{\arg\min}\ \left\|\operatorname{Softmax}(QK^\top)V-
\operatorname{Softmax}(\widetilde Q\widetilde K^\top)\widehat V\right\|_F^2 .
$$

The displayed final factor is $\widehat V$ although the preceding definition uses $\widetilde V$. The main body names FFN inputs but gives no numbered FFN loss.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`reassembly/cr_module.py` L406–436](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L406-L436)

```python
    def compute_output(self, x, weights, attention_mask, position_ids, function="qkv"):
        if function == "qkv":
            output = self.qkv_function(
                x, weights, attention_mask.repeat(x.shape[0], 1, 1, 1), position_ids
            )
        elif function == "fc1":
            output = self.fc_function(x, weights)
        elif function == "post_attn_norm":
            output = self.post_attn_fc(x, weights)
        else:
            raise NotImplementedError
        return output

    def compute_qoutput(self, x, weights, attention_mask, position_ids, function="qkv"):
        if function == "qkv":
            x = self.layer.q_proj.act_quantizer(x)
            weights = self.layer.q_proj.weight_quantizer(weights)
            output = self.qkv_qfunction(
                x, weights, attention_mask.repeat(x.shape[0], 1, 1, 1), position_ids
            )
        elif function == "fc1":
            x = self.layer.act_quantizer(x)
            weights = self.layer.weight_quantizer(weights)
            output = self.fc_function(x, weights)
        elif function == "post_attn_norm":
            x = self.layer.act_quantizer(x)
            weights = self.layer.weight_quantizer(weights)
            output = self.post_attn_fc(x, weights)
        else:
            raise NotImplementedError
        return output
```

[`reassembly/cr_module.py` L448–455](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L448-L455)

```python
        ori_output = self.compute_output(
            ori_x, ori_weights, attention_mask, position_ids, function
        )
        qoutput = self.compute_qoutput(
            processed_x, processed_weights, attention_mask, position_ids, function
        )
        mse_loss = F.mse_loss(ori_output, qoutput).item()
        return mse_loss
```

[`models/int_qllm_llama_layer.py` L59](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L59)

```python
        self.down_proj_crm = CRModule(self.up_proj, args.channel_ratio)
```

[`models/int_qllm_llama_layer.py` L88–91](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L88-L91)

```python
        self.input_layernorm_crm = CRModule(self.self_attn, args.channel_ratio)
        self.post_attention_layernorm_crm = CRModule(
            self.mlp.up_proj, args.channel_ratio, self.mlp.act_fn
        )
```

Compute the reference from the retained original features and weights. Quantize the processed input and vertically stacked weight once each using the grids in steps 6–8. Attention borrows the Q projection’s quantizers. Both FFN sites borrow the up projection’s quantizers, even when the actual matrix is down. This works with the common dynamic last-axis rules. No adapter enters these calls. The chosen tensor’s mean squared error is converted to a scalar.

**Comparison · Match up to a constant reduction factor for a fixed output shape.** The candidate uses the value projected from the quantized trial operands, consistent with the preceding $\widetilde V$ definition. The code resolves the notation ambiguity.

### 23. Compute the local attention reference and trial

**Main body** · §4.1.3, Eq. (6), ends with attention applied to V. The displayed expression omits head indexing, rotary position embedding, logit scaling and masking. It does not include an output projection.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`reassembly/cr_module.py` L260–295](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L260-L295)

```python
    def qkv_function(self, x, weights, attention_mask, position_ids):
        x = x.to(weights.dtype)
        bsz, q_len, _ = x.size()
        q_output = self.layer.num_heads * self.layer.head_dim
        kv_output = self.layer.num_key_value_heads * self.layer.head_dim
        q_weight = weights[:q_output, :]
        k_weight = weights[q_output : q_output + kv_output, :]
        v_weight = weights[q_output + kv_output :, :]

        query_states = F.linear(x, q_weight)
        key_states = F.linear(x, k_weight)
        value_states = F.linear(x, v_weight)

        query_states = query_states.view(
            bsz, q_len, self.layer.num_heads, self.layer.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            bsz, q_len, self.layer.num_key_value_heads, self.layer.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            bsz, q_len, self.layer.num_key_value_heads, self.layer.head_dim
        ).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        cos, sin = self.layer.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin, position_ids
        )

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.layer.num_key_value_groups)
        value_states = repeat_kv(value_states, self.layer.num_key_value_groups)

        attn_weights = torch.matmul(
            query_states, key_states.transpose(2, 3)
        ) / math.sqrt(self.layer.head_dim)
```

[`reassembly/cr_module.py` L308–317](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L308-L317)

```python
            attn_weights = attn_weights + attention_mask
            attn_weights = torch.max(
                attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min)
            )

        attn_weights = nn.functional.softmax(
            attn_weights, dim=-1, dtype=torch.float32
        ).to(query_states.dtype)
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output
```

[`reassembly/cr_module.py` L319–349](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L319-L349)

```python
    def qkv_qfunction(self, x, weights, attention_mask, position_ids):
        x = x.to(weights.dtype)
        bsz, q_len, _ = x.size()
        q_output = self.layer.num_heads * self.layer.head_dim
        kv_output = self.layer.num_key_value_heads * self.layer.head_dim
        q_weight = weights[:q_output, :]
        k_weight = weights[q_output : q_output + kv_output, :]
        v_weight = weights[q_output + kv_output :, :]

        query_states = F.linear(x, q_weight)
        key_states = F.linear(x, k_weight)
        value_states = F.linear(x, v_weight)

        query_states = query_states.view(
            bsz, q_len, self.layer.num_heads, self.layer.head_dim
        ).transpose(1, 2)
        key_states = key_states.view(
            bsz, q_len, self.layer.num_key_value_heads, self.layer.head_dim
        ).transpose(1, 2)
        value_states = value_states.view(
            bsz, q_len, self.layer.num_key_value_heads, self.layer.head_dim
        ).transpose(1, 2)

        kv_seq_len = key_states.shape[-2]
        cos, sin = self.layer.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin, position_ids
        )

        key_states = repeat_kv(key_states, self.layer.num_key_value_groups)
        value_states = repeat_kv(value_states, self.layer.num_key_value_groups)
```

[`reassembly/cr_module.py` L351–362](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L351-L362)

```python
        # use_act_quant = self.layer.qkt_matmul.use_act_quant
        # self.layer.qkt_matmul.use_act_quant = True
        # query_states = self.layer.qkt_matmul.quant_x1(query_states)
        # key_states = self.layer.qkt_matmul.quant_x2(key_states)
        # self.layer.qkt_matmul.use_act_quant = use_act_quant

        # attn_weights = self.layer.qkt_matmul(
        #     query_states, key_states.transpose(2, 3)
        # ) / math.sqrt(self.layer.head_dim)
        attn_weights = torch.matmul(
            query_states, key_states.transpose(2, 3)
        ) / math.sqrt(self.layer.head_dim)
```

[`reassembly/cr_module.py` L375–389](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L375-L389)

```python
            attn_weights = attn_weights + attention_mask
            attn_weights = torch.max(
                attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min)
            )

        attn_weights = nn.functional.softmax(
            attn_weights, dim=-1, dtype=torch.float32
        ).to(query_states.dtype)
        # use_act_quant = self.layer.pv_matmul.use_act_quant
        # self.layer.pv_matmul.use_act_quant = True
        # attn_weights = self.layer.pv_matmul.quant_x1(attn_weights)
        # value_states = self.layer.pv_matmul.quant_x2(value_states)
        # self.layer.pv_matmul.use_act_quant = use_act_quant
        attn_output = torch.matmul(attn_weights, value_states)
        return attn_output
```

Cast features to the weight dtype. Slice Q rows of length $HD$, then K and V of length $H_{kv}D$ each. View each projection as batch × length × heads × head width and swap the middle axes. Here $H$ and $H_{kv}$ count query and KV heads, and $D$ is head width. Use the model’s rotary module with the cached positions, then repeat K and V heads into $H/H_{kv}$ consecutive copies per original head. Apply $QK^\top/\sqrt D$, add the repeated causal mask, floor at the dtype minimum, take FP32 softmax along keys, cast to Q’s dtype and multiply by V. Both sides return $[B,H,L,D]$ before O. The disabled operand-rounding calls are comments. The dispatcher in step 22 calls `attention_mask.repeat` before entering either attention helper. A missing mask would fail there despite the helpers’ conditional mask checks.

**Comparison · Match in the comparison point.** The release supplies LLaMA attention details and omits a second low-bit rounding of Q, K and V in this search. The installed student includes that rounding.

### 24. Compute the two local FFN comparisons

**Main body** · §4.1.3 describes comparing original and reassembled outputs and names the FFN. Eq. (6) gives the attention example only. The main body does not specify which FFN intermediate to compare.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`reassembly/cr_module.py` L391–404](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L391-L404)

```python
    def fc_function(self, x, weights):
        out = F.linear(x.to(weights.dtype), weights)
        return out

    def post_attn_fc(self, x, weights):
        B, N, C = x.shape
        Cout, C = weights.shape
        half_Cout = Cout // 2
        out = self.fc_function(x, weights).reshape(B, N, Cout)
        x1 = out[..., :half_Cout]
        x2 = out[..., half_Cout:]
        x1 = self.act_fn(x1)
        out = x1 * x2
        return out
```

[`reassembly/cr_module.py` L411–414](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L411-L414)

```python
        elif function == "fc1":
            output = self.fc_function(x, weights)
        elif function == "post_attn_norm":
            output = self.post_attn_fc(x, weights)
```

[`reassembly/cr_module.py` L426–433](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L426-L433)

```python
        elif function == "fc1":
            x = self.layer.act_quantizer(x)
            weights = self.layer.weight_quantizer(weights)
            output = self.fc_function(x, weights)
        elif function == "post_attn_norm":
            x = self.layer.act_quantizer(x)
            weights = self.layer.weight_quantizer(weights)
            output = self.post_attn_fc(x, weights)
```

For `post_attn_norm`, split the concatenated linear result in half on the final axis, apply the model’s activation to the gate half, and multiply by the up half. Compare that product before the down map. For `fc1`, start with the captured gated product and compare the plain down projection. Each side casts the input to its matrix dtype. No bias, residual, next normalization or full block loss enters either local comparison.

**Comparison · Release choice.** The two searches optimize different local tensors. The down search uses the original product even if a separate gate/up trial would change it.

### 25. Keep the first strictly better threshold

**Main body** · §4.1.3, Eq. (6), asks for a grid minimizer. The main body does not give a tie rule, a sentinel, or a fallback for a grid with no scored point.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`reassembly/cr_module.py` L228–244](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L228-L244)

```python
                loss = self.compute_loss(
                    x,
                    split_x,
                    weight,
                    splited_weight,
                    attention_mask,
                    position_ids,
                    function,
                )
                losses.append(loss)
                if loss < min_loss:
                    min_loss = loss
                    best_th = th
                    best_num_additional_channels = num_additional_channels
                previous_num_additional_channels = num_additional_channels
            cnt += 1
            th -= step
```

[`reassembly/cr_module.py` L258](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L258)

```python
        return best_th
```

[`models/int_qllm_llama_layer.py` L199–212](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L199-L212)

```python
    def output_reassembly(
        self, crm, x, x_max, attention_mask, position_ids, linear_projs, function
    ):
        th = crm.find_threshold(
            x,
            x_max,
            attention_mask,
            position_ids,
            linear_projs,
            function=function,
        )

        crm.find_outlier_channels_and_store(x_max, th)
        if crm.outlier_channel_idx is not None:
```

Only strictly smaller scalar MSE replaces the incumbent. Ties keep the earlier, typically larger threshold. If no candidate beats 100000, the initial maximum survives. A positive constant peak vector gives no nonzero split. No guard handles a zero threshold before division. Only the chosen scalar is returned. The trial indices, transformed tensors and candidate scales are discarded.

**Comparison · Qualified match.** This minimizes over the visited candidates below the sentinel. It does not compare against the original grid’s zero-split error.

## Installing the map

### 26. Store the split plan and expand parameters

**Main body** · §4.1.1, Eq. (3), duplicates the weight column and divides the activation among copies. §4.3 precomputes indices on calibration data. The main body does not describe adapter initialization relative to the split.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`reassembly/cr_module.py` L130–141](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L130-L141)

```python
    def find_outlier_channels_and_store(self, x_max, th):
        with torch.no_grad():
            outlier_channel_idx = (x_max > th).nonzero().view(-1)
            num_disassembly, scaling_factors = self.find_outlier_channels(x_max, th)
            scaling_factors = scaling_factors.repeat_interleave(num_disassembly.int())
            if len(outlier_channel_idx) != 0:
                del self.outlier_channel_idx
                del self.num_disassembly
                del self.scaling_factors
                self.register_buffer("outlier_channel_idx", outlier_channel_idx)
                self.register_buffer("num_disassembly", num_disassembly)
                self.register_buffer("scaling_factors", scaling_factors)
```

[`models/int_qllm_llama_layer.py` L211–226](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L211-L226)

```python
        crm.find_outlier_channels_and_store(x_max, th)
        if crm.outlier_channel_idx is not None:
            num_additional_channels = (
                crm.num_disassembly.int().sum().item() - linear_projs[0].weight.shape[1]
            )
            crm.num_additional_channels = num_additional_channels
            crm.num_channels = linear_projs[0].weight.shape[1]
            print(f"Disassembling layer {crm.name}")
            print(f"Introduce additional {num_additional_channels} channels")
            self.disassemble_fc(crm.num_disassembly, linear_projs)

            x = crm.disassemble_x(
                x,
                crm.num_disassembly,
                crm.scaling_factors,
            )
```

[`models/int_qllm_llama_layer.py` L151–163](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L151-L163)

```python
    def disassemble_fc(self, num_disassembly, fcs):
        if not isinstance(fcs, list):
            fcs = [fcs]
        for idx, fc in enumerate(fcs):
            fc.weight.data = torch.repeat_interleave(
                fc.weight.data, num_disassembly.int(), dim=1
            )
            fc.in_features = fc.weight.shape[1]

            if isinstance(fc, LoRAQuantLinear):
                fc.lora_A.data = torch.repeat_interleave(
                    fc.lora_A.data, num_disassembly.int(), dim=1
                )
```

Test $m_i>\theta$ strictly. Recompute counts and reciprocals and repeat each reciprocal once per copy. Register outlier IDs, the length-$C$ count vector and the length-$(C+k)$ scales only if outliers exist. Otherwise the site remains the identity. For a split site, expand the actual weight matrices along input dimension 1 and make the identical expansion of each initialized adapter $A$. Apply the same activation split to the saved first sequence. $B$ spans output rows and stays unchanged.

**Comparison · Match on Eq. (3).** Repeating $A$ changes the starting low-rank basis and couples the copies at initialization, though they are free to move separately during fitting.

### 27. Recompute the pairing in expanded coordinates

**Main body** · §4.1.2, Eq. (5) and the following paragraph, put assembly after disassembly while excluding split channels. The main body does not say to choose the threshold using one map and install a newly computed map.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`models/int_qllm_llama_layer.py` L228–229](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L228-L229)

```python
            crm.find_similar_channels_and_store(x, linear_projs)
            self.assemble_fc(crm.src_idx, crm.dst_idx, linear_projs)
```

[`reassembly/cr_module.py` L118–128](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L118-L128)

```python
    def find_similar_channels(self, x, fcs, num_merged_channels, scaling_factors):
        B, N, C = x.shape
        x = x.view(B * N, C)

        fc_weight = self.combine_fc_weight(fcs)

        x = x.float()
        src_idx, dst_idx, scores = bipartite_soft_matching_x_w(
            x, fc_weight, num_merged_channels, scaling_factors
        )
        return src_idx, dst_idx, scores
```

[`reassembly/cr_module.py` L143–152](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L143-L152)

```python
    def find_similar_channels_and_store(self, x, fcs):
        src_idx, dst_idx, scores = self.find_similar_channels(
            x, fcs, self.num_additional_channels, self.scaling_factors
        )
        del self.src_idx
        del self.dst_idx
        print("Score: {}".format(scores))
        self.register_buffer("src_idx", src_idx)
        self.register_buffer("dst_idx", dst_idx)
        self.have_assembled = True
```

[`assembly/ca_module.py` L12–17](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/assembly/ca_module.py#L12-L17)

```python
    b = x.shape[0]
    t = x.shape[1]
    r = min(r, t // 2)

    if r <= 0:
        return do_nothing, do_nothing
```

[`assembly/ca_module.py` L21–24](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/assembly/ca_module.py#L21-L24)

```python
        xa, xb = x[..., ::2], x[..., 1::2]
        # wa, wb shape: [cout, C/2]
        wa, wb = w[..., ::2], w[..., 1::2]
        xa_c, xb_c = xa.shape[1], xb.shape[1]
```

[`assembly/ca_module.py` L32–55](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/assembly/ca_module.py#L32-L55)

```python
        xdist = torch.cdist(xa.t(), xb.t(), p=2.0)
        scores_a = torch.zeros(xa_c, xb_c, device=x.device)
        scores_b = torch.zeros(xa_c, xb_c, device=x.device)
        scores_fast = torch.zeros(xa_c, xb_c, device=x.device)
        for i in range(xb_c):
            scores_a[i, :] = (wa[:, i].unsqueeze(1) * xdist[i]).sum(0)
        for j in range(xb_c):
            scores_b[:, j] = (wb[:, j].unsqueeze(1) * (xdist[:, j])).sum(0)
        scores_fast = (scores_a + scores_b).pow(2)
        scores = scores_fast

        if scaling_factors is not None:
            split_mask = scaling_factors != 1.0
            split_mask_a = split_mask[::2]
            split_index_a = split_mask_a.nonzero().squeeze()

            split_mask_b = split_mask[1::2]
            split_index_b = split_mask_b.nonzero().squeeze()
            scores.index_fill_(
                dim=0, index=split_index_a, value=torch.finfo(scores.dtype).max
            )
            scores.index_fill_(
                dim=1, index=split_index_b, value=torch.finfo(scores.dtype).max
            )
```

[`assembly/ca_module.py` L76–86](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/assembly/ca_module.py#L76-L86)

```python
        node_min, node_idx = scores.min(dim=-1)
        # edge_idx shape: [C/2]
        # Keep the r most similar edges. index of a
        edge_idx = node_min.argsort(dim=-1, descending=False)

        # unm_idx shape: [C/2 -r]
        # unm_idx = edge_idx[r:]  # Unassembled Channels
        # src_idx shape: [r]
        src_idx = edge_idx[:r]  # Assembled Channels
        dst_idx = node_idx[src_idx]
    return src_idx, dst_idx, scores[src_idx, dst_idx]
```

Rescore the expanded, scaled features and expanded weights. The matcher caps $k$ at half the expanded width rounded down, which is inactive under the released budget. Mask repeated entries on both sides in place with the largest finite value via `scaling_factors != 1.0`. Use the same row-minimum selection and register the two parity-local index vectors. If $C+k$ is odd, there is one more even column than odd columns. Both scoring loops use `range(xb_c)`, leaving the last even row’s source term zero. If eligible, that row is ranked using only the destination term squared.

**Comparison · Partial match.** Installation follows the paper’s order but still uses the weight-sum score. A copy inserted before an ordinary channel can change its parity and its eligible partners.

### 28. Fold the merge into each weight and adapter input factor

**Main body** · §4.1.2, Eq. (4), prescribes $x_iw_i+x_jw_j\approx\frac{x_i+x_j}{2}(w_i+w_j)$ and hence $w_i+w_j$ for the merged weight. The main body gives no index convention or analogous rule for a randomly initialized low-rank factor.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`models/int_qllm_llama_layer.py` L165–197](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L165-L197)

```python
    def assemble_fc(self, src_idx, dst_idx, fcs):
        if not isinstance(fcs, list):
            fcs = [fcs]
        for idx, fc in enumerate(fcs):
            cout, cin = fc.weight.shape
            dev = fc.weight.device
            dtype = fc.weight.dtype
            ori_src_idx = torch.arange(0, cin, 2, device=dev)
            ori_dst_idx = torch.arange(1, cin, 2, device=dev)
            src_idx_ = ori_src_idx[src_idx]
            dst_idx_ = ori_dst_idx[dst_idx]
            r = src_idx_.nelement()

            channel_mask = torch.ones(cin, device=dev, dtype=dtype)
            channel_mask[src_idx_] = 0.0

            src_weight = fc.weight.gather(dim=-1, index=src_idx_.expand(cout, r))
            fc.weight.data.scatter_reduce_(
                dim=-1, index=dst_idx_.expand(cout, r), src=src_weight, reduce="sum"
            )
            fc.weight.data = fc.weight.data.index_select(
                -1, (channel_mask != 0).nonzero().squeeze()
            )
            fc.in_features = (channel_mask != 0).sum()

            if isinstance(fc, LoRAQuantLinear):
                src_weight = fc.lora_A.gather(dim=-1, index=src_idx_.expand(fc.r, r))
                fc.lora_A.data.scatter_reduce_(
                    dim=-1, index=dst_idx_.expand(fc.r, r), src=src_weight, reduce="sum"
                )
                fc.lora_A.data = fc.lora_A.data.index_select(
                    -1, (channel_mask != 0).nonzero().squeeze()
                )
```

Recover physical indices in the expanded arrays. Gather the selected source columns before modifying destinations, scatter-add into the existing destination columns in place and retain only the unmasked columns in order. Apply the same procedure to each $A$ with $r$ rows. No division occurs on the weight side. Set the input width to the number of survivors.

**Comparison · Match on the weight sum.** Every participating projection and its adapter return to width $C$. The installed weights now correspond to the recomputed edges.

### 29. Apply the installed activation map on each forward

**Main body** · §4.3 precomputes selectors and calls for runtime operations after nonlinear predecessors. §§4.1.1–4.1.2, Eqs. (3)–(4), specify the activation split and average. Runtime pseudocode appears only outside the main body.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`reassembly/cr_module.py` L524–559](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/reassembly/cr_module.py#L524-L559)

```python
    def forward(self, x, size=None):
        if self.outlier_channel_idx is not None:
            if x.ndim == 2:
                x = x.unsqueeze(0)
            B, N, C = x.shape
            x = x.view(B * N, C)
            x = torch.repeat_interleave(
                x, self.num_disassembly.int().to(x.device), dim=1
            )
            x = x * self.scaling_factors.unsqueeze(0).to(x.device)
            C = x.shape[1]
            x = x.view(B, N, C)

        # only perform assembly after find_similar_channels
        if self.have_assembled:
            B, N, C = x.shape
            if size is None:
                size = torch.ones_like(x[0, 0])
                size = size.view(1, 1, C)

            x = assembly(
                x * size,
                self.src_idx.to(x.device),
                self.dst_idx.to(x.device),
                self.num_additional_channels,
                mode="sum",
            )
            size = assembly(
                size,
                self.src_idx.to(x.device),
                self.dst_idx.to(x.device),
                self.num_additional_channels,
                mode="sum",
            )
            x = x / size
        return x
```

When active, flatten the first two axes, repeat columns and multiply by the stored reciprocal vector, reshape, then sum and divide by sizes using step 20. Reuse the installed edges for every token. No new maxima or thresholds are fitted. With no plan and `have_assembled=False`, the input passes through unchanged.

**Index example.** For $x=(1,3,10,5,2,6)$, one weight row $(1,1,3,1,1,1)$ and $\theta=8$, channel 2 needs two copies. The trial merges original $4\to1$, then splits, yielding $x'=(1,2.5,5,5,5,6)$ and $w'=(1,2,3,3,1,1)$. Installation splits first, then chooses expanded $0\to5$, yielding $x'=(3,5,5,5,1.5,6)$ and $w'=(1,3,3,1,2,1)$. Both widths are six. The example fixes the threshold to isolate the ordering effect.

**Comparison · Match for runtime splitting and averaging.** The search loss need not be the error of the installed pair map, even before the student’s extra attention rounding.

## Preparing the fit

### 30. Save the channel state before fitting

**Main body** · §4.3 states that the channel indices are precomputed. The main body does not specify a checkpoint schema, save timing or resume protocol.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L288–296](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L288-L296)

```python
    if args.resume_reassembly:
        qllm_cr_parameters = torch.load(args.resume_reassembly)
    else:
        qllm_cr_parameters = {}

    if args.resume_lora:
        qllm_lora_parameters = torch.load(args.resume_lora)
    else:
        qllm_lora_parameters = {}
```

[`quantize/qllm.py` L338–346](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L338-L346)

```python
            sub_layers_dict = get_qlayer_cr_state_dict(sub_layers)
            qllm_cr_parameters[r] = sub_layers_dict
            torch.save(
                qllm_cr_parameters,
                os.path.join(args.output_dir, f"qllm_cr_parameters.pth"),
            )
        if args.plot_act_max:
            plot_act_min_max(args, r, "before_learning")
        free_dict()
```

[`train_utils.py` L182–186](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L182-L186)

```python
def get_qlayer_cr_state_dict(sub_layers):
    return_dict = OrderedDict()
    for idx, sub_layer in enumerate(sub_layers):
        return_dict[idx] = sub_layer.qllm_sm_state_dict()
    return return_dict
```

[`models/int_qllm_llama_layer.py` L328–336](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L328-L336)

```python
    def qllm_sm_state_dict(self, destination=None, prefix="", keep_vars=False):
        if destination is None:
            destination = OrderedDict()
        for name, param in self.named_buffers():
            if "crm" in name:
                destination[prefix + name] = (
                    param if keep_vars else param.detach().cpu()
                )
        return destination
```

[`quantize/qllm.py` L44–46](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L44-L46)

```python
def free_dict():
    oc_maxmin_dict.clear()
    oc_feat_dict.clear()
```

On a fresh round, collect detached CPU copies of named buffers whose names contain `crm`. Index the outer dictionary by round and the inner one by within-window decoder index. For an active site the essential entries are the original outlier indices, repeat counts, expanded reciprocals, source indices and destination indices. The selected threshold itself, Python flags and widths are absent. Save the growing dictionary to the same `qllm_cr_parameters.pth` path after each newly fitted map group. Clear both hook dictionaries before the next collection.

**Comparison · Release choice.** The map file describes how to transform a fresh base model. It contains no fitted projection matrices.

### 31. Choose the trainable parameters and reset the optimizer

**Main body** · §4.2 freezes the quantized base and describes learning the two low-rank factors. §5 names AdamW with linear decay. The main body does not specify trainable norm gains, parameter grouping, warmup or weight decay.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L282–286](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L282-L286)

```python
    num_update_steps_per_epoch = math.ceil(args.nsamples / args.batch_size)
    if args.max_train_steps is None:
        args.max_train_steps = args.epochs * num_update_steps_per_epoch
    else:
        args.epochs = math.ceil(args.max_train_steps / num_update_steps_per_epoch)
```

[`quantize/qllm.py` L348–372](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L348-L372)

```python
        sub_layers = to_float(sub_layers)

        # Optimizer
        if args.use_lora:
            mark_only_lora_as_trainable(sub_layers, args, logger, "all")

        (
            normal_params,
            scale_params,
            normal_params_names,
            scale_params_names,
        ) = get_lws_parameters(sub_layers, r)
        optimizer = torch.optim.AdamW(
            [
                {"params": normal_params, "lr": args.lr},
                {"params": scale_params, "lr": args.lr},
            ],
            weight_decay=args.wd,
        )
        lr_scheduler = get_scheduler(
            name=args.lr_scheduler_type,
            optimizer=optimizer,
            num_warmup_steps=0,
            num_training_steps=args.max_train_steps,
        )
```

[`train_utils.py` L137–141](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L137-L141)

```python
def to_float(sub_layers):
    with torch.no_grad():
        for sub_layer_idx in range(len(sub_layers)):
            sub_layers[sub_layer_idx] = sub_layers[sub_layer_idx].float()
    return sub_layers
```

[`train_utils.py` L39–57](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L39-L57)

```python
    for sub_layer_idx in range(len(sub_layers)):
        sub_layer = sub_layers[sub_layer_idx]
        for n, p in sub_layer.named_parameters():
            p.requires_grad = False

        if args.use_lora:
            for n, p in sub_layer.named_parameters():
                if "lora_" in n:
                    p.requires_grad = True
            if bias == "none":
                pass
            elif bias == "all":
                for n, p in sub_layer.named_parameters():
                    if "bias" in n:
                        p.requires_grad = True
                    elif "norm" in n:
                        p.requires_grad = True
                    elif "prompt" in n:
                        p.requires_grad = True
```

[`train_utils.py` L16–30](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L16-L30)

```python
    for sub_layer_idx in range(len(sub_layers)):
        for n, p in sub_layers[sub_layer_idx].named_parameters():
            if not p.requires_grad:
                continue
            if "scale" in n:
                scale_params.append(p)
                scale_params_names.append(
                    "round{}_sub{}_{}".format(round_idx, sub_layer_idx, n)
                )
            else:
                normal_params.append(p)
                normal_params_names.append(
                    "round{}_sub{}_{}".format(round_idx, sub_layer_idx, n)
                )
    return normal_params, scale_params, normal_params_names, scale_params_names
```

Convert floating parameters and buffers to FP32 after installing the maps. Freeze all parameters, then enable `lora_` names and, through the `"all"` branch, names containing `bias`, `norm` or `prompt`. In the standard bias-free LLaMA blocks this includes the two original RMSNorm gains as well as all adapter factors. A stored projection bias, if present, would also qualify. The ordinary dynamic scales are recomputed tensors and stay outside the optimizer. The separate scale group gets the same learning rate.

Each round starts a new AdamW and scheduler. Use zero weight decay, no warmup, the script’s initial learning rate and $10\lceil128/1\rceil=1280$ steps. The PyTorch AdamW defaults give moment coefficients $(0.9,0.999)$ and $\epsilon=10^{-8}$. For update index $t=0,\ldots,1279$ the linear schedule uses $\eta_0(1-t/1280)$.

**Comparison · Partial match.** The optimizer, schedule and frozen projection weights agree. Training the internal normalization gains adds degrees of freedom beyond the low-rank correction.

## Student forward

### 32. Run the quantized window on the student prefix

**Main body** · §4.2 minimizes reconstruction error at the end of several consecutive blocks, accounting for error inherited from already reconstructed layers. The main body does not specify a flag interface.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`train_utils.py` L99–115](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L99-L115)

```python
def obtain_studnet_output(sub_layers, inp, attention_mask, position_ids, args):
    for sub_layer_idx in range(len(sub_layers)):
        sub_layers[sub_layer_idx].set_quant_state(
            weight_quant=args.wbits < 16,
            act_quant=args.abits < 16,
        )
        if sub_layer_idx == 0:
            out = sub_layers[sub_layer_idx](
                inp, attention_mask=attention_mask, position_ids=position_ids
            )[0]
        else:
            out = sub_layers[sub_layer_idx](
                out,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )[0]
    return out
```

[`quantize/int_linear.py` L65–67](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/int_linear.py#L65-L67)

```python
    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant
```

[`quantize/int_matmul.py` L26–42](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/int_matmul.py#L26-L42)

```python
    def set_quant_state(self, weight_quant: bool = False, act_quant: bool = False):
        self.use_weight_quant = weight_quant
        self.use_act_quant = act_quant

    def quant_x1(self, x1):
        if self.use_act_quant:
            x1 = self.x1_quantizer(x1)
        return x1

    def quant_x2(self, x2):
        if self.use_act_quant:
            x2 = self.x2_quantizer(x2)
        return x2

    def forward(self, x1, x2):
        out = self.matmul_func(x1, x2)
        return out
```

The helper name is spelled `obtain_studnet_output` in the release. Both switches are true for every supplied bit pair. The first decoder takes the current student slot, later decoders take their predecessor’s hidden sequence, and only the last hidden sequence is returned. Each decoder uses the residual order in step 12 and the installed maps in step 29. Matrix-product operands are quantized by explicit helper calls. The matrix-product wrapper itself only multiplies.

**Comparison · Match.** The loss can include earlier-window error because the student is never reset to the current teacher input.

### 33. Evaluate a projection during training and after folding

**Main body** · §4.2, unnumbered forward equation, gives $Y=\operatorname{quant}(X)\operatorname{quant}(W_p)+\operatorname{quant}(X)A_pB_p$. After fitting it prescribes $\operatorname{quant}(W_p+A_pB_p)$.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/int_linear_lora.py` L73–97](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/int_linear_lora.py#L73-L97)

```python
    def forward(self, input: torch.Tensor):
        if self.use_temporary_parameter:
            weight = self.temp_weight
            bias = self.temp_bias
        elif self.use_weight_quant:
            weight = self.weight_quantizer(self.weight)
            bias = self.bias
        else:
            weight = self.weight
            bias = self.bias

        if self.use_act_quant and not self.disable_input_quant:
            input = self.act_quantizer(input)

        if self.r > 0 and not self.merged and self.use_weight_quant:
            out = self.fwd_func(
                input,
                weight + self.lora_B @ self.lora_A * self.scaling,
                bias,
                **self.fwd_kwargs
            )
        else:
            out = self.fwd_func(input, weight, bias, **self.fwd_kwargs)

        return out
```

[`quantize/int_linear.py` L22–28](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/int_linear.py#L22-L28)

```python
        self.fwd_kwargs = dict()
        self.fwd_func = F.linear
        self.weight = org_module.weight
        if org_module.bias is not None:
            self.bias = org_module.bias
        else:
            self.bias = None
```

[`quantize/int_linear.py` L44–45](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/int_linear.py#L44-L45)

```python
        self.disable_input_quant = disable_input_quant
        self.use_temporary_parameter = False
```

The temporary-parameter flag stays false. First fake-quantize the weight, then the input. With the rank-four adapter unmerged and weight quantization active, use a single floating linear operation

$$
Y=Q_a(X)\left[Q_w(W)+(BA)/4\right]^\top+b .
$$

The bias, if present, is applied once. With both quantizers disabled, even a nonzero unmerged adapter would be skipped. With `merged=True`, the projection instead computes $Q_a(X)Q_w(W_{\rm stored})^\top+b$.

**Comparison · Match in real arithmetic after absorbing the scale into a factor.** The single combined matrix, explicit multiplier and autocast determine finite-precision rounding. During fitting the correction bypasses weight rounding.

### 34. Project heads, rotate Q and K, and place the cache boundary

**Main body** · §4.1.3 defines Q, K and V as separate projections. Eq. (6) is an attention search objective. The main body does not specify the model’s rotary coordinates, grouped-query repetition or KV-cache write point.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`models/int_llama_layer.py` L9–13](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_llama_layer.py#L9-L13)

```python
from transformers.models.llama.modeling_llama import (
    repeat_kv,
    rotate_half,
    apply_rotary_pos_emb,
)
```

[`models/int_llama_layer.py` L127–134](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_llama_layer.py#L127-L134)

```python
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.layer_idx = org_module.layer_idx
```

[`models/int_llama_layer.py` L220–239](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_llama_layer.py#L220-L239)

```python
        bsz, q_len, _ = hidden_states.size()

        query_states = (
            self.q_proj(hidden_states)
            .view(bsz, q_len, self.num_heads, self.head_dim)
            .transpose(1, 2)
        )
        key_states = (
            self.k_proj(hidden_states)
            .view(bsz, q_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )
        value_states = (
            self.v_proj(hidden_states)
            .view(bsz, q_len, self.num_key_value_heads, self.head_dim)
            .transpose(1, 2)
        )

        kv_seq_len = key_states.shape[-2]
        if past_key_value is not None:
```

[`models/int_llama_layer.py` L246–260](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_llama_layer.py#L246-L260)

```python
            kv_seq_len += past_key_value.get_usable_length(kv_seq_len, self.layer_idx)
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin, position_ids
        )

        if past_key_value is not None:
            cache_kwargs = {"sin": sin, "cos": cos}  # Specific to RoPE models
            key_states, value_states = past_key_value.update(
                key_states, value_states, self.layer_idx, cache_kwargs
            )

        # repeat k/v heads if n_kv_heads < n_heads
        key_states = repeat_kv(key_states, self.num_key_value_groups)
        value_states = repeat_kv(value_states, self.num_key_value_groups)
```

With $H$ query heads, $H_{kv}$ key/value heads and $D=d_{\rm model}/H$, reshape each projection to $[B,L,H_{\ast},D]$ and transpose to $[B,H_{\ast},L,D]$. Use the checkpoint’s copied rotary module, the effective KV length and position IDs. For standard unscaled LLaMA RoPE, form angles $p\,\theta_{\rm rope}^{-2i/D}$ for position $p$ and $0\le i<D/2$ using the model’s base. Duplicate this vector along the last axis for the two halves. Apply $v\cos(\phi)+\operatorname{rotateHalf}(v)\sin(\phi)$, where $\operatorname{rotateHalf}([a,b])=[-b,a]$ on contiguous halves. A checkpoint-specific rotary module takes precedence. With a cache object, append rotated keys and unrotated values through its update before repeating heads and before the extra operand rounding. Without one, attend over the current sequence. Repeat each KV head consecutively $H/H_{kv}$ times.

**Comparison · Compatible with the projection definitions.** The cache retains outputs of already quantized projections upstream of the separate Q/K/V operand grids. Calibration passes no cache.

### 35. Round Q and K before the scaled dot product

**Main body** · §5 specifies low-bit intermediate activations except the softmax probability. Eq. (6) in §4.1.3 does not show additional Q and K quantizers inside the attention calculation.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`models/int_llama_layer.py` L194–199](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_llama_layer.py#L194-L199)

```python
        self.qkt_matmul = QuantMatMul(
            args.q_quant_params, args.k_quant_params, matmul_func=torch.matmul
        )
        self.pv_matmul = QuantMatMul(
            args.p_quant_params, args.v_quant_params, matmul_func=torch.matmul
        )
```

[`models/int_llama_layer.py` L262–266](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_llama_layer.py#L262-L266)

```python
        query_states = self.qkt_matmul.quant_x1(query_states)
        key_states = self.qkt_matmul.quant_x2(key_states)
        attn_weights = self.qkt_matmul(
            query_states, key_states.transpose(2, 3)
        ) / math.sqrt(self.head_dim)
```

[`models/int_llama_layer.py` L274–287](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_llama_layer.py#L274-L287)

```python
        if attention_mask is not None:
            if attention_mask.size() != (bsz, 1, q_len, kv_seq_len):
                raise ValueError(
                    f"Attention mask should be of size {(bsz, 1, q_len, kv_seq_len)}, but is {attention_mask.size()}"
                )
            attn_weights = attn_weights + attention_mask
            attn_weights = torch.max(
                attn_weights, torch.tensor(torch.finfo(attn_weights.dtype).min)
            )

        # upcast attention to fp32
        attn_weights = nn.functional.softmax(
            attn_weights, dim=-1, dtype=torch.float32
        ).to(query_states.dtype)
```

Round Q and repeated K independently over head width, then transpose K. Divide the product by $\sqrt D$. Require an additive mask of shape $[B,1,L_q,L_{kv}]$ when present. Add it and lower-bound logits by the smallest finite value of their dtype. Compute softmax along the last axis in FP32 and convert the result to Q’s dtype.

**Comparison · Match with §5’s low-bit operand policy.** The deployed QK product has two extra rounding operations relative to the threshold trial. Probability bypass preserves the cast floating value.

### 36. Multiply probabilities by rounded V and finish the block

**Main body** · §4.1.3, Eq. (6), multiplies softmax probabilities by values. §5 exempts probabilities from low-bit rounding and exempts O from channel reassembly.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`models/int_llama_layer.py` L288–291](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_llama_layer.py#L288-L291)

```python
        attn_weights = self.pv_matmul.quant_x1(attn_weights)
        value_states = self.pv_matmul.quant_x2(value_states)
        attn_output = self.pv_matmul(attn_weights, value_states)
        attn_output = torch.matmul(attn_weights, value_states)
```

[`models/int_llama_layer.py` L299–307](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_llama_layer.py#L299-L307)

```python
        attn_output = attn_output.transpose(1, 2)
        attn_output = attn_output.reshape(bsz, q_len, self.hidden_size)

        attn_output = self.o_proj(attn_output)

        if not output_attentions:
            attn_weights = None

        return attn_output, attn_weights, past_key_value
```

[`models/int_qllm_llama_layer.py` L131–141](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L131-L141)

```python
        hidden_states = residual + hidden_states

        # Fully Connected
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.post_attention_layernorm_crm(hidden_states)

        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        outputs = (hidden_states,)
```

[`models/int_qllm_llama_layer.py` L61–68](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L61-L68)

```python
    def forward(self, x):
        x1 = self.gate_proj(x)
        x1 = self.act_fn(x1)
        x2 = self.up_proj(x)
        x = x1 * x2
        x = self.down_proj_crm(x)
        x = self.down_proj(x)
        return x
```

The P quantizer returns immediately at 16 bits. V is quantized over head width. The second `torch.matmul` overwrites the wrapper result with a product of those same operands, so V remains quantized. Transpose back and concatenate heads into the hidden dimension. The O projection quantizes its own input across this whole dimension. Add the residual, apply post-attention RMSNorm and the gate/up map, evaluate both projections, multiply the activated gate and up, then apply the down map and projection before adding the second residual. Neither residual sum receives a standalone low-bit grid.

**Comparison · Match for P, V and the O exemption.** The actual rounding boundaries are projection inputs, projection weights and selected matrix-product operands. The FFN nonlinearity and residual additions use floating tensors.

## Fitting and folding

### 37. Minimize the final hidden-state error

**Main body** · §4.2 fits consecutive blocks to their original final output. §5 gives the minibatch size, epochs and schedule. The main body gives no numbered loss for this stage, no shuffling rule and no gradient-accumulation order.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L275–276](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L275-L276)

```python
    attention_mask = cache["attention_mask"]
    loss_func = torch.nn.MSELoss()
```

[`quantize/qllm.py` L379–421](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L379-L421)

```python
        updated_steps = 0
        losses = []

        if args.resume_lora and r in qllm_lora_parameters:
            sub_layers_dict = qllm_lora_parameters[r]
            load_qlayer_lora_state_dict(sub_layers, sub_layers_dict)
        else:
            for e in range(args.epochs):
                start_time = time.time()
                randperm = torch.randperm(args.nsamples)
                num_batch = args.nsamples // args.batch_size

                epoch_losses = []

                for batch_idx in range(num_batch):
                    sample_idxes = randperm[
                        batch_idx * args.batch_size : (batch_idx + 1) * args.batch_size
                    ]

                    batch_loss = 0.0
                    optimizer.zero_grad()
                    for sample_id in sample_idxes:
                        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                            inp = quant_inps[sample_id].unsqueeze(0)

                            # student
                            out = obtain_studnet_output(
                                sub_layers, inp, attention_mask, position_ids, args
                            )

                            loss = loss_func(
                                out, fp_inps[sample_id].to(out.device)
                            ) / len(sample_idxes)

                        if not math.isfinite(loss.item()):
                            logger.info("Loss is NAN, stopping training")
                            pdb.set_trace()

                        loss.backward()
                        batch_loss += loss.item()

                    optimizer.step()
                    lr_scheduler.step()
```

[`quantize/qllm.py` L429–432](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L429-L432)

```python
                    updated_steps += 1
                    if updated_steps >= args.max_train_steps:
                        # break when the number of steps is reached, typically in hundreds
                        break
```

For each fresh epoch draw a CPU `torch.randperm` of the calibration indices. Use floor division for the number of complete batches. Clear gradients once per batch. For sample $s$, evaluate the student on `quant_inps[s]` under CUDA BF16 autocast with FP32 master parameters. Compare the output $[1,L,d]$ to its teacher slot $[L,d]$ by broadcasting the leading singleton. The loss per batch of size $b$ is

$$
\mathcal L=\frac{1}{b}\sum_{s\in\mathrm{batch}}\frac{\|F_{\rm student}(h_s^q)-h_s^{\rm teacher,out}\|_F^2}{Ld}.
$$

Backpropagate each sample’s divided loss, take one AdamW step, then one scheduler step. The active loop uses no explicit gradient clipping or loss scaler. A nonfinite loss invokes the debugger. The supplied batch size divides 128 exactly. Neither labels nor intermediate-layer losses enter this fit.

**Comparison · Match on multi-block reconstruction.** The release fixes the reduction, sampling order and update timing. All four blocks receive gradients from one final output.

### 38. Write the fitted state before merging

**Main body** · §4.2 describes absorbing trained factors and storing the quantized weight. The main body gives no intermediate checkpoint format.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L455–460](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L455-L460)

```python
            sub_layers_dict = get_qlayer_lora_state_dict(sub_layers)
            qllm_lora_parameters[r] = sub_layers_dict
            torch.save(
                qllm_lora_parameters,
                os.path.join(args.output_dir, f"qllm_lora_parameters.pth"),
            )
```

[`train_utils.py` L175–179](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L175-L179)

```python
def get_qlayer_lora_state_dict(sub_layers):
    return_dict = OrderedDict()
    for idx, sub_layer in enumerate(sub_layers):
        return_dict[idx] = sub_layer.qllm_lora_state_dict()
    return return_dict
```

[`models/int_qllm_llama_layer.py` L318–326](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L318-L326)

```python
    def qllm_lora_state_dict(self, destination=None, prefix="", keep_vars=False):
        if destination is None:
            destination = OrderedDict()
        for name, param in self.named_parameters():
            if "lora" in name or "norm" in name:
                destination[prefix + name] = (
                    param if keep_vars else param.detach().cpu()
                )
        return destination
```

Save a cumulative `qllm_lora_parameters.pth` keyed by round, local decoder index and parameter name. Select names containing `lora` or `norm` and copy detached values to CPU while the window is FP32. This includes internal norm gains. A bias with neither name fragment would escape this filter even if trainable. No optimizer, scheduler, permutation, final normalization or base weight is saved by this helper.

**Comparison · Release choice.** This is a pre-merge replay file. It cannot by itself produce a model with the right channel order or a complete set of stored weights.

### 39. Merge into the floating base and requantize on use

**Main body** · §4.2, final unnumbered formula, absorbs the correction into the original reassembled weight before quantization, $\operatorname{quant}(W_p+A_pB_p)$. It recognizes a possible new rounding error.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L466–468](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L466-L468)

```python
        if args.use_lora:
            with torch.no_grad():
                lora_merge(sub_layers, logger, r, args)
```

[`train_utils.py` L189–206](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L189-L206)

```python
def lora_merge(sub_layers, logger, round_idx, args):
    for sub_layer_idx in range(len(sub_layers)):
        sub_layer = sub_layers[sub_layer_idx]
        for name, module in sub_layer.named_modules():
            if isinstance(module, (LoRAQuantLinear)):
                logger.info(
                    "Merging weight for layer {}: {}".format(
                        round_idx * args.num_layer + sub_layer_idx, name
                    )
                )
                weight_diff = (
                    module.lora_B.float() @ module.lora_A.float() * module.scaling
                )
                after_training_weight = (module.weight.float() + weight_diff).to(
                    module.weight.dtype
                )
                module.weight.data = after_training_weight.data
                module.merged = True
```

[`quantize/int_linear_lora.py` L77–78](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/int_linear_lora.py#L77-L78)

```python
        elif self.use_weight_quant:
            weight = self.weight_quantizer(self.weight)
```

[`quantize/int_linear_lora.py` L87–95](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/int_linear_lora.py#L87-L95)

```python
        if self.r > 0 and not self.merged and self.use_weight_quant:
            out = self.fwd_func(
                input,
                weight + self.lora_B @ self.lora_A * self.scaling,
                bias,
                **self.fwd_kwargs
            )
        else:
            out = self.fwd_func(input, weight, bias, **self.fwd_kwargs)
```

Under no-grad, form $\Delta=B_{\rm float}A_{\rm float}/4$ and add it to the floating reassembled base. Cast to that weight’s dtype, replace its data and set `merged=True`. The factors remain registered but do not run again. The next forward recomputes the dynamic grid of the sum, including its extrema.

**Rounding example.** With $W=(0,1,15)$, $x=(0,1,0)$ and $\Delta=(0,0.25,0)$, the four-bit weight step is one and $x$ is representable. Fitting gives the selected coefficient $1.25$ from $Q_4(W)+\Delta$. The stored middle weight after addition is $1.25$, but $Q_4(W+\Delta)$ returns $1$ there.

**Comparison · Match for the merge order.** The code stores a floating sum in the live layer and quantizes when it is called. The two rounding orders are observably different.

### 40. Propagate the folded student and replace the window

**Main body** · §4.2 reconstructs sequentially to expose later groups to preceding absorption and quantization errors. The main body does not specify the time of a storage cast.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L470–489](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L470-L489)

```python
        # get next layer input
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                for sample_idx in range(args.nsamples):
                    quant_inps[sample_idx] = obtain_studnet_output(
                        sub_layers,
                        quant_inps[sample_idx].unsqueeze(0),
                        attention_mask,
                        position_ids,
                        args,
                    )

        if args.plot_act_max:
            plot_act_min_max(args, r, "after_learning")
            free_hook(handlers)
            free_dict()

        sub_layers = to_half(sub_layers)
        sub_layers = to_dev(sub_layers, "cpu")
        replace_ori_layer(layers, sub_layers, r, args)
```

[`train_utils.py` L144–148](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L144-L148)

```python
def to_half(sub_layers):
    with torch.no_grad():
        for sub_layer_idx in range(len(sub_layers)):
            sub_layers[sub_layer_idx] = sub_layers[sub_layer_idx].to(torch.bfloat16)
    return sub_layers
```

[`train_utils.py` L126–128](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L126-L128)

```python
def replace_ori_layer(layers, sub_layers, round_idx, args):
    for sub_layer_idx in range(len(sub_layers)):
        layers[round_idx * args.num_layer + sub_layer_idx] = sub_layers[sub_layer_idx]
```

[`quantize/qllm.py` L298–299](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L298-L299)

```python
    num_round = model.config.num_hidden_layers // args.num_layer
    for r in range(num_round):
```

[`quantize/qllm.py` L497–501](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L497-L501)

```python
    tune_last_ln(lm, quant_inps, fp_inps, logger, args)

    del quant_inps
    del fp_inps
    model.config.use_cache = use_cache
```

Replay every student slot once through the merged window with both grids enabled, no gradients and BF16 autocast. Overwrite student slots with the outputs. The teacher slots already contain the unmodified window’s outputs. Only after replay, convert floating parameters and buffers to BF16, move the window to CPU and install it at its original indices. Continue at step 10 with the next slice. After all rounds, run the final norm fit, then restore the original cache setting. Diagnostic hooks when enabled collect extrema without changing these outputs.

**Comparison · Match on propagation.** The replay uses FP32 master weights before the final BF16 storage cast. Re-running the installed BF16 prefix can therefore differ from the inputs used to fit the next group.

### 41. Construct a separate final RMSNorm target

**Main body** · §4.2 discusses block reconstruction and low-rank projection weights. The main body does not describe an additional fit of the model’s last RMSNorm or a learned shift.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L690–708](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L690-L708)

```python
def tune_last_ln(lm, quant_inps, fp_inps, logger, args):
    model = lm.model
    dev = lm.device

    logger.info(f"=== Tuning the last ln ===")
    model.model.norm = model.model.norm.to(dev)
    if args.learn_ln_no_bias:
        last_ln = model.model.norm
    else:
        last_ln = LearnableLlamaRMSNorm(model.model.norm)

    logger.info(last_ln)
    # obtain output of full-precision model
    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=torch.bfloat16):
            for j in range(args.nsamples):
                fp_inps[j] = last_ln(fp_inps[j].unsqueeze(0))

    last_ln = last_ln.float()
```

[`quantize/learnable_norm.py` L9–33](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/learnable_norm.py#L9-L33)

```python
class LearnableLlamaRMSNorm(nn.Module):
    def __init__(self, ori_norm, eps=1e-6):
        """
        LlamaRMSNorm is equivalent to T5LayerNorm
        """
        super().__init__()
        self.ori_norm = ori_norm
        self.bias = torch.nn.Parameter(
            torch.zeros(ori_norm.weight.shape, device=ori_norm.weight.device)
        )
        self.variance_epsilon = eps
        self.use_temporary_parameter = False

    def forward(self, hidden_states):
        input_dtype = hidden_states.dtype
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        weight = self.ori_norm.weight
        bias = self.bias

        return (
            (weight * hidden_states + bias).to(input_dtype)
            if bias is not None
            else (weight * hidden_states).to(input_dtype)
        )
```

All supplied scripts leave `--learn_ln_no_bias` off. Wrap the original final norm, retain its weight, and attach a zero-initialized trainable shift. Use the wrapper’s fixed $\epsilon=10^{-6}$. Reduce the mean square in FP32 over the last axis, multiply by reciprocal RMS, apply gain and shift, then cast back to the incoming dtype. With the initial gain and zero bias, write normalized teacher targets into the teacher slots before converting the wrapper to FP32.

**Comparison · Additional release step.** This target is defined by the new wrapper. Its epsilon and cast order can matter even before fitting.

### 42. Fit the final gain and shift

**Main body** · §5 specifies the AdamW schedule for reconstruction. The main body does not extend the algorithm explicitly to a final gain-and-bias optimization.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L709–723](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L709-L723)

```python
    params = []
    params_names = []
    for n, p in last_ln.named_parameters():
        params.append(p)
        params_names.append(n)

    optimizer = torch.optim.AdamW(
        [{"params": params, "lr": args.lr}], weight_decay=args.wd
    )
    lr_scheduler = get_scheduler(
        name=args.lr_scheduler_type,
        optimizer=optimizer,
        num_warmup_steps=0,
        num_training_steps=args.max_train_steps,
    )
```

[`quantize/qllm.py` L727–761](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L727-L761)

```python
    updated_steps = 0
    losses = []
    loss_func = torch.nn.MSELoss()

    for e in range(args.epochs):
        start_time = time.time()
        randperm = torch.randperm(args.nsamples)
        num_batch = args.nsamples // args.batch_size

        epoch_losses = []

        for batch_idx in range(num_batch):
            sample_idxes = randperm[
                batch_idx * args.batch_size : (batch_idx + 1) * args.batch_size
            ]

            batch_loss = 0.0
            optimizer.zero_grad()
            for sample_id in sample_idxes:
                with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                    inp = quant_inps[sample_id].unsqueeze(0)

                    # student
                    out = last_ln(inp)
                    loss = loss_func(out, fp_inps[sample_id]) / len(sample_idxes)

                if not math.isfinite(loss.item()):
                    logger.info("Loss is NAN, stopping training")
                    pdb.set_trace()

                loss.backward()
                batch_loss += loss.item()

            optimizer.step()
            lr_scheduler.step()
```

[`quantize/qllm.py` L769–772](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L769-L772)

```python
            updated_steps += 1
            if updated_steps >= args.max_train_steps:
                # break when the number of steps is reached, typically in hundreds
                break
```

[`quantize/qllm.py` L792–794](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L792-L794)

```python
    last_ln = last_ln.to(torch.bfloat16)
    last_ln = last_ln.to("cpu")
    model.model.norm = last_ln
```

Optimize all wrapper parameters in one fresh group with the same step count, learning rate, no warmup and zero weight decay. Reshuffle each epoch, use the folded student slots as input, and minimize MSE to the normalized teacher slots. Backpropagate the divided losses as in step 37. Install the resulting BF16 CPU wrapper. This call occurs after the round loop even when every round came from saved state.

**Comparison · Additional release step.** The terminal normalization changes the hidden states used by the vocabulary head. Neither round dictionary contains these final fitted parameters.

## Inference and reload

### 43. Run the live model through the vocabulary head

**Main body** · §4.3 precomputes indices and discusses Triton runtime reassembly. §5 describes low-bit weights and activations with floating softmax probabilities. §5.2 mentions QUIK W4A4 kernels. The main body does not specify a PyTorch serialization format.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`main.py` L47–52](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L47-L52)

```python
    parser.add_argument(
        "--save_dir",
        default=None,
        type=str,
        help="direction for saving fake quantization model",
    )
```

[`main.py` L241–245](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/main.py#L241-L245)

```python
    if args.save_dir:
        lm.model.save_pretrained(args.save_dir)
        lm.tokenizer.save_pretrained(args.save_dir)

    evaluate(lm, args, logger)
```

[`eval.py` L52–60](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/eval.py#L52-L60)

```python
        elif (
            "llama" in args.model
            or "Llama" in args.model
            or "vicuna" in args.model
            or "alpaca" in args.model
        ):
            lm.model = lm.model.to(lm.device)

    if args.eval_ppl:
```

[`eval.py` L81–90](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/eval.py#L81-L90)

```python
            nsamples = testenc.numel() // lm.seqlen
            use_cache = lm.model.config.use_cache
            lm.model.config.use_cache = False
            lm.model.eval()
            nlls = []

            for i in tqdm(range(nsamples)):
                batch = testenc[:, (i * lm.seqlen) : ((i + 1) * lm.seqlen)].to(
                    lm.device
                )
```

[`eval.py` L93–101](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/eval.py#L93-L101)

```python
                elif (
                    "llama" in args.model
                    or "Llama" in args.model
                    or "vicuna" in args.model
                    or "alpaca" in args.model
                ):
                    outputs = lm.model.model(batch)
                hidden_states = outputs[0]
                logits = lm.model.lm_head(hidden_states)
```

[`eval.py` L118](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/eval.py#L118)

```python
            lm.model.config.use_cache = use_cache
```

[`models/LMClass.py` L144–153](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/LMClass.py#L144-L153)

```python
    def _model_call(self, inps):
        """
        inps: a torch tensor of shape [batch, sequence]
        the size of sequence may vary from call to call
        returns: a torch tensor of shape [batch, sequence, vocab] with the
        logits returned from the model
        """
        with torch.no_grad():

            return self.model(inps)["logits"]
```

For model outputs, the scripts supply `--output_dir` and leave `--save_dir` unset. The optional `save_pretrained` calls are skipped. The live model moves to the selected device. For the full-sequence path, use evaluation mode, temporarily disable the cache, take each complete contiguous segment, run the embedding, installed decoders and fitted final norm, then apply the model’s vocabulary head directly. The block wrappers remain merged and quantization-enabled after replay. Embedding and head retain the weights from model setup. For the separate task interface, the model call returns its logits field. No rounding grids are added at the vocabulary head by this driver.

**Comparison · Different representation.** The traced scripts execute floating PyTorch operators on dequantized operands. No packed weight writer or call to the paper’s Triton/QUIK inference path was located at this commit. Packed inference equivalence is unverified.

### 44. Restore a saved map onto fresh projections

**Main body** · §4.3 explains that precomputed indices are reusable. The main body gives no procedure for loading the two state files. No release shell script passes a resume flag.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L288–296](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L288-L296)

```python
    if args.resume_reassembly:
        qllm_cr_parameters = torch.load(args.resume_reassembly)
    else:
        qllm_cr_parameters = {}

    if args.resume_lora:
        qllm_lora_parameters = torch.load(args.resume_lora)
    else:
        qllm_lora_parameters = {}
```

[`quantize/qllm.py` L329–337](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L329-L337)

```python
        free_hook(act_min_max_handlers + act_handlers)
        if args.resume_reassembly and r in qllm_cr_parameters:
            sub_layers_dict = qllm_cr_parameters[r]
            load_qlayer_cr_state_dict(sub_layers, sub_layers_dict, dev)
            with torch.no_grad():
                perform_reassembly_with_state_dict(sub_layers)
        else:
            with torch.no_grad():
                perform_reassembly(sub_layers, attention_mask, position_ids)
```

[`train_utils.py` L156–172](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L156-L172)

```python
def load_qlayer_cr_state_dict(sub_layers, state_dict, dev):
    for idx, sub_layer in enumerate(sub_layers):
        sub_layer.load_state_dict(state_dict[idx], strict=False)
        for name, module in sub_layer.named_modules():
            if isinstance(module, CRModule):
                suffixes = [
                    "outlier_channel_idx",
                    "num_disassembly",
                    "scaling_factors",
                    "src_idx",
                    "dst_idx",
                ]
                for suffix in suffixes:
                    key = f"{name}.{suffix}"
                    value = state_dict[idx][key].to(dev)
                    delattr(module, suffix)
                    module.register_buffer(f"{suffix}", value)
```

[`quantize/qllm.py` L156–168](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L156-L168)

```python
def perform_reassembly_with_state_dict(sub_layers):
    for sub_layer_idx in range(len(sub_layers)):
        sub_layer = sub_layers[sub_layer_idx]
        for name, module in sub_layer.named_modules():
            if isinstance(module, CRModule):
                name = module.name

                if "input_layernorm" in name:
                    sub_layer.input_layernorm_output_reassembly_with_state_dict()
                elif "post_attention_layernorm" in name:
                    sub_layer.post_attention_layernorm_output_reassembly_with_state_dict()
                elif "down_proj" in name:
                    sub_layer.fc1_output_output_reassembly_with_state_dict()
```

[`models/int_qllm_llama_layer.py` L231–250](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/models/int_qllm_llama_layer.py#L231-L250)

```python
    def output_reassembly_with_state_dict(self, crm, linear_projs):
        device = linear_projs[0].weight.device
        crm.outlier_channel_idx.to(device)
        crm.num_disassembly.to(device)
        crm.scaling_factors.to(device)
        crm.src_idx.to(device)
        crm.dst_idx.to(device)
        if crm.outlier_channel_idx is not None:
            num_additional_channels = (
                crm.num_disassembly.int().sum().item() - linear_projs[0].weight.shape[1]
            )
            crm.num_additional_channels = num_additional_channels
            crm.num_channels = linear_projs[0].weight.shape[1]
            print(f"Disassembling layer {crm.name}")
            print(f"Introduce additional {num_additional_channels} channels")
            self.disassemble_fc(crm.num_disassembly, linear_projs)

            print(f"Assembling layer {crm.name}")
            self.assemble_fc(crm.src_idx, crm.dst_idx, linear_projs)
            crm.have_assembled = True
```

This optional branch still constructs fresh wrappers and collects teacher targets. If the round exists, load its layer state non-strictly, then explicitly fetch all five buffers for every map. The loader moves them to the working device and registers them. Repeat and merge the original weights and adapter input factors with the stored indices, recompute widths, and restore the assembly flag. The second set of `.to(device)` calls discards its return values. The loader has already assigned the moved buffers. No rematching occurs. A missing round takes the ordinary search branch.

**Comparison · Release-only gap.** An identity site can have none of the five keys because step 26 registers buffers only for a nonempty outlier set. Direct indexing can raise `KeyError` before the identity check, despite `strict=False`.

### 45. Restore adapters and reconstruct the remaining state

**Main body** · §4.2 specifies the folded quantized weight but gives no restart algorithm, random-state restoration rule or model loader.

**Code** · `653a329e4a5bf17b9296854617e093b7d45643b9`

[`quantize/qllm.py` L382–386](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L382-L386)

```python
        if args.resume_lora and r in qllm_lora_parameters:
            sub_layers_dict = qllm_lora_parameters[r]
            load_qlayer_lora_state_dict(sub_layers, sub_layers_dict)
        else:
            for e in range(args.epochs):
```

[`train_utils.py` L151–153](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/train_utils.py#L151-L153)

```python
def load_qlayer_lora_state_dict(sub_layers, state_dict):
    for idx, sub_layer in enumerate(sub_layers):
        sub_layer.load_state_dict(state_dict[idx], strict=False)
```

[`quantize/qllm.py` L466–480](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L466-L480)

```python
        if args.use_lora:
            with torch.no_grad():
                lora_merge(sub_layers, logger, r, args)

        # get next layer input
        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=torch.bfloat16):
                for sample_idx in range(args.nsamples):
                    quant_inps[sample_idx] = obtain_studnet_output(
                        sub_layers,
                        quant_inps[sample_idx].unsqueeze(0),
                        attention_mask,
                        position_ids,
                        args,
                    )
```

[`quantize/qllm.py` L497–501](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/quantize/qllm.py#L497-L501)

```python
    tune_last_ln(lm, quant_inps, fp_inps, logger, args)

    del quant_inps
    del fp_inps
    model.config.use_cache = use_cache
```

If the adapter dictionary contains the round, copy its tensors non-strictly after configuring the optimizer, skip that round’s fitting loop, then merge and replay exactly once. The two flags are independent. Loading an adapter without the same channel map can associate columns with different features. Resume does not restore the random stream. Skipping permutations can affect later initializations and the always-executed final normalization fit. The optional full-model save is a separate branch. The checkout does not establish that a stock model loader rebuilds these custom modules and non-buffer flags.

**Comparison · Release choice with a reproduction limit.** Replaying partial state and refitting the terminal norm does not guarantee a bitwise round trip of the live model.

## Verification boundary

The paper source is the local ICLR 2024 manuscript, arXiv:2310.08041v3. All 21 shell recipes and the cited Git blobs were readable. No appendix statement supplies a missing main-body operation. The specific checkpoint, tokenizer revision, cached spans and training hardware are external to the scripts. The project pins Transformers 4.37.2 and sets a lower bound on PyTorch. Checkpoint-provided normalization, rotary tables and cache behavior are delegated to those model components.

The pair ranking, multi-source averaging, odd-width scoring, trial-weight preservation, zero-row quantizer behavior, fold-order example and missing-key replay case were checked with isolated CPU operations from this revision. A full LLaMA calibration run, end-to-end checkpoint reload and packed-kernel execution were not verified. The available PyTorch build was CPU-only and the environment lacked Transformers and Datasets. The installation manifest also leaves some eager imports undeclared as direct dependencies, including Ray, ShortUUID and FastChat (`main.py` L13, `eval.py` L7–11, `pyproject.toml` L15–30).

Source excerpts from [ModelTC/QLLM, Apache License 2.0](https://github.com/ModelTC/QLLM/blob/653a329e4a5bf17b9296854617e093b7d45643b9/LICENSE).
