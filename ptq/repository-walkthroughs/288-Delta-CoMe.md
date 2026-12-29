# 288 · Delta-CoMe: Training-Free Delta-Compression with Mixed-Precision for Large Language Models

[NeurIPS 2024 manuscript](https://proceedings.neurips.cc/paper_files/paper/2024/file/37664246a1e07e212ddacea6e5a523f2-Paper-Conference.pdf) · [Local manuscript text](https://proceedings.neurips.cc/paper_files/paper/2024/file/37664246a1e07e212ddacea6e5a523f2-Paper-Conference.pdf) · [thunlp/Delta-CoMe at `646a1fbf3443295c4b04aba27334c6bc5aa3df4f`](https://github.com/thunlp/Delta-CoMe/tree/646a1fbf3443295c4b04aba27334c6bc5aa3df4f)

## Define the delta and the release boundary

[Sections 3.1–3.2, Eqs. 1–3, pp. 4–5](https://proceedings.neurips.cc/paper_files/paper/2024/file/37664246a1e07e212ddacea6e5a523f2-Paper-Conference.pdf#page=4) assume that a base matrix $W_b$ is shared across tasks. The task-specific information lies in $\Delta=W_{\rm task}-W_b$. In a singular expansion, removing component $i$ contributes $\sigma_i^2$ to squared Frobenius error. The method spends more bits on the first few components and progressively fewer on the tail.

The release links `bash run.sh` for Llama ([README.md L28–32](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/README.md#L28-L32)). Its compression stage needs a previously saved decomposition and local model paths ([run.sh L12–25](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/run.sh#L12-L25)). It also imports the following classes.

[llama.py L6–9](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L6-L9)

```python
import quant

from gptq import GPTQ, Observer
from utils import find_layers, DEV, set_seed, get_wikitext2, get_ptb, get_c4, get_ptb_new, get_c4_new, get_loaders, export_quant_table, gen_conditions
```

The pinned checkout contains neither a `gptq.py` module nor a definition of `class GPTQ` in its Python files. The requirements at [requirements.txt L1–12](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/requirements.txt#L1-L12) do not identify a provider of this custom interface. The source establishes the intended grouping, calibration operands, calls and export. The actual second-order update inside `fasterquant` and its treatment of the two factors remain unverified.

## Prepare enough singular vectors

The separate `--use_svd` branch requires editing the base and output paths ([load_delta.py L64–70](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/load_delta.py#L64-L70)). The helper loads the two models and computes the difference for attention and MLP weights. It makes the subtraction before the explicit float conversion in the SVD helper.

[load_delta.py L25–38](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/load_delta.py#L25-L38)

```python
def load_model(base_model,finetuned_model,dim_attn,save_path):
    base_model = AutoModelForCausalLM.from_pretrained(base_model,torch_dtype=torch.bfloat16).to(device)
    finetuned_model = AutoModelForCausalLM.from_pretrained(finetuned_model,torch_dtype=torch.bfloat16).to(device)
    
    param_dict = dict()
    for k,v in base_model.state_dict().items():
        if "self_attn" in k or "mlp" in k:
            if ".weight" in k:
                delta = finetuned_model.state_dict()[k] - v
                dim = dim_attn
                
                if "mlp" in k:
                    dim = int(dim * 1.45)
                U,S,V = decomposition(delta, dim=dim)
```

[load_delta.py L14–22](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/load_delta.py#L14-L22)

```python
def decomposition(masked_input_tensor,dim=None):
    U , S , V = torch.svd(masked_input_tensor.to(torch.float32))
    
    outlier_U , outlier_V = None, None
    
    if dim is not None:
        U , S , V = U[:, :dim],S[:dim] ,V[:, :dim]
    
    return U, S, V 
```

The saved dictionary includes the base and three factors, with the factors narrowed to bfloat16 ([load_delta.py L40–49](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/load_delta.py#L40-L49)). The code stores $V$ in columns and later transposes it. Its default `--dim` is 256 ([load_delta.py L55–61](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/load_delta.py#L55-L61)). The multiplier of 1.45 consequently gives MLP rank 371. These defaults do not supply all columns requested by the compression script.

[run.sh L1–11](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/run.sh#L1-L11)

```bash
attn_fp16_cols=(0) # number of fp16 columns 
mlp_fp16_cols=(0) # number of fp16 columns
attn_int8_cols=(2)
mlp_int8_cols=(2) 
attn_int4_cols=(0)  
mlp_int4_cols=(0) 
attn_int3_cols=(32)
mlp_int3_cols=(32)
attn_int2_cols=(968)
mlp_int2_cols=(1428)
bits=("8 3 2") # bits for quantization, if use int8, int3,int2, use "8 3 2"
```

The desired attention rank is $2+32+968=1002$. The MLP rank is $2+32+1428=1462$. Under this helper's multiplier, an attention dimension of at least 1,009 is required to obtain all 1,462 MLP columns, assuming the original matrix supports the rank. Slicing a shorter saved decomposition stops at the available width without manufacturing additional components.

## Resolve the actual bit schedule

[run.sh L17–25](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/run.sh#L17-L25)

```bash
for (( i=0; i<1; i++ )); do 
  CUDA_VISIBLE_DEVICES=$((i + 1)) python llama.py ${models[$i]} \
    c4 \
    --wbits 4 \
    --true-sequential \
    --act-order \
    --groupsize 128 \
    --saved_delta_path ${delta_paths[$i]} \
    --save_compressed_delta_dir ${save_dir[$i]} \
```

The script requests C4, sequential calibration, activation ordering and groups of 128. The parser defaults to 128 calibration examples and damping 0.01 ([utils/utils.py L50–53](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/utils/utils.py#L50-L53)). The four-bit argument allows entry through the driver's width check ([llama.py L694–703](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L694-L703)). It does not fix the precision of each singular vector. The separate list expanded at [run.sh L26–36](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/run.sh#L26-L36) is parsed as integers ([utils/utils.py L75–88](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/utils/utils.py#L75-L88)).

The mapper builds cumulative endpoints for each projection family ([llama.py L233–262](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L233-L262)). With zero columns at sixteen and four bits, the requested schedule is as follows.

| Interval, exclusive end | Attention | MLP | Precision per factor |
|---|---|---|---|
| Leading | $[0,2)$ | $[0,2)$ | 8 bits |
| Middle | $[2,34)$ | $[2,34)$ | 3 bits |
| Tail | $[34,1002)$ | $[34,1462)$ | 2 bits |

[Equations 6–7, pp. 6–7](https://proceedings.neurips.cc/paper_files/paper/2024/file/37664246a1e07e212ddacea6e5a523f2-Paper-Conference.pdf#page=6) count both sides of each retained rank. For a 4,096-square attention projection the charge is $(2\cdot8+32\cdot3+968\cdot2)(4096+4096)=4096^2$ bits, exactly one bit per original matrix entry. For a 4,096 by 11,008 MLP matrix the corresponding charge is about 0.9942 bits per entry. These figures exclude singular values, quantizer metadata and the shared base.

## Replay calibration in execution order

The first-block catcher stores the hidden inputs and recovers the attention mask and position IDs ([llama.py L277–307](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L277-L307)). The script then reads the saved dictionary, replaces projection children with delta wrappers and installs modified attention and MLP forwards ([llama.py L314–321](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L314-L321), [llama.py L213–231](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L213-L231), [llama.py L196–211](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L196-L211)). The optional initial full-precision interval is skipped by this schedule ([llama.py L324–331](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L324-L331)).

The loop over widths is **inside** the loop over layers. Every projection is pointed at the current rank interval before the calibration passes begin.

[llama.py L336–344](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L336-L344)

```python
            if args.true_sequential:
                sequential = [['self_attn.k_proj', 'self_attn.v_proj', 'self_attn.q_proj'],['self_attn.o_proj'],['mlp.up_proj', 'mlp.gate_proj'],['mlp.down_proj']]

            for names in sequential: 
                for name in names:
                    pre_col = index_dict[f"self_attn_{bit}"][0] if "self_attn" in name else index_dict[f"mlp_{bit}"][0]
                    cur_col = index_dict[f"self_attn_{bit}"][-1] if "self_attn" in name else index_dict[f"mlp_{bit}"][-1]
                        
                    layer.get_submodule(name).pre_quant(pre_col=pre_col,cur_col=cur_col)
```

[llama.py L55–58](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L55-L58)

```python
    def pre_quant(self,cur_col,pre_col=0):
        self.U = self.U_total[:,pre_col:cur_col] 
        self.S = self.S_total[pre_col:cur_col]
        self.V = self.V_total[:,pre_col:cur_col]
```

Keys, values and queries form the first group, followed by output projection, the two MLP input projections and the down projection. The patched attention and MLP forwards route the active quantizer to each projection ([llama.py L98–116](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L98-L116), [llama.py L170–170](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L170-L170), [llama.py L177–193](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L177-L193)).

## Fit the right factor before the left

[Section 3.3, Eqs. 4–5, p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/37664246a1e07e212ddacea6e5a523f2-Paper-Conference.pdf#page=5) weights error by the inputs encountered by each factor. The first pass targets $V^\top$ using the original projection input. The second targets $U$ using $\Sigma\widehat V^\top X$. The code selects the component and configures the **current** width.

[llama.py L346–358](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L346-L358)

```python
            for names in sequential: 
                for ii in range(2):
                    quant_type = "V" if ii == 0 else "U"
                    
                    for name in names:
                        name = f"model.layers.{i}." + name        
                        gptq = GPTQ(model.get_submodule(name), quant_type=quant_type,observe=args.observe)
                        gptq.quantizer.configure(bit, perchannel=True, sym=args.sym, mse=False)
                        gptqs[name] = gptq
                    
                    gptqs["quant_type"] = quant_type
                    for j in range(args.nsamples):
                        outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
```

[llama.py L74–84](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L74-L84)

```python
        if gptq is not None:
            if quant_type == "V":
                gptq.add_batch(x[0].data, x[0].data)
            else:
                y = x.clone()
                w_ = (torch.diag(self.S) @ self.V.T).to(x.dtype)
                y = y @ w_.T
                gptq.add_batch(y[0].data, y[0].data)
    
        w = (self.base + self.U @ torch.diag(self.S) @ self.V.T).to(x.dtype)
        return x @ w.T
```

For row-oriented batches the intermediate is $X\widehat V\Sigma$. It is the transpose of the paper's column-oriented expression. The left pass uses the wrapper's current right factor. The intended dependence on the quantized factor requires the imported solver to update that state.

[llama.py L360–366](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L360-L366)

```python
                    for k,v in gptqs.items():
                        if "proj" in k:
                            gptq = v
                            scale, zero, g_idx, error = gptq.fasterquant(percdamp=args.percdamp, groupsize=args.groupsize, actorder=args.act_order, name=k.rsplit(".")[-1] + f".{quant_type}")
                            quantizers['%s.%s.%d' % (k,gptqs['quant_type'],bit)] = (gptqs[name].quantizer.cpu(), scale.cpu(), zero.cpu(), g_idx.cpu(), bit, args.groupsize)
                    
                    gptqs.clear()
```

The call passes group size, damping and activation ordering. In the record assignment the key uses `k` but the quantizer object uses `gptqs[name]`, with `name` left over from construction. For a multi-projection group this can associate several entries with the last constructed quantizer object. The returned scales, zeros and group indices come from the current call.

## Follow the running base to reload

After the two passes the driver replays the layer, folds every nonfinal interval into its running base and swaps activation buffers.

[llama.py L368–376](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L368-L376)

```python
            for j in range(args.nsamples):
                outs[j] = layer(inps[j].unsqueeze(0), attention_mask=attention_mask, position_ids=position_ids)[0]
            
            for names in sequential:
                for name in names:
                    if bit != bits[-1]:
                        layer.get_submodule(name).post_quant(bit=bit,name=f"model.layers.{i}." + name) 
            
            inps, outs = outs, inps
```

The swap is also inside the width loop. Thus the next precision of the same block can see the previous partial block's output as its input. Reading Eq. 5 alone would not establish that replay schedule.

[llama.py L60–69](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L60-L69)

```python
    def post_quant(self,bit,name):
        if args.save_trained_path is not None:
            tmp[name + f".U_{bit}"] = self.U
            tmp[name + f".S_{bit}"] = self.S
            tmp[name + f".V_{bit}"] = self.V
            
            if tmp.get(name + ".base") is None:
                tmp[name + ".base"] = self.base

        self.base = self.base + self.U @ torch.diag(self.S) @ self.V.T
```

The last correction remains live. Export forms its product separately ([llama.py L635–650](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L635-L650)) and writes a **dense** weight.

[llama.py L663–667](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/llama.py#L663-L667)

```python
                    compressed_delta[name + "." + subname + ".weight"] = (base + delta).to(torch.bfloat16)
    
    torch.save(compressed_delta, save_compressed_delta_dir)
    if args.save_trained_path is not None:
        torch.save(tmp, args.save_trained_path)
```

The optional factor dictionary requires `--save_trained_path`, absent from the launcher. The merge command uses a non-strict state-dictionary load ([load_delta.py L6–12](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/load_delta.py#L6-L12), [load_delta.py L71–78](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/load_delta.py#L71-L78)). The shell array for its destination is initially empty ([run.sh L14–15](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/run.sh#L14-L15), [run.sh L42–46](https://github.com/thunlp/Delta-CoMe/blob/646a1fbf3443295c4b04aba27334c6bc5aa3df4f/run.sh#L42-L46)), so a destination must be supplied for that stage. The default saved weight already contains the base. Its byte size cannot be compared directly with the ideal mixed-precision factor count.
