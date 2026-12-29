# Decomper | Which hidden states train the compensation biases?

**Xinhao Huang, You-Liang Huang and Zeyi Wen.** *Representation Drift Compensation: A Near-Zero Inference Cost Enhancement for LLM Decomposition*, ICML 2026. [Conference manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=1) · [Local PDF](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf) · [Pinned source tree](https://github.com/xinhaoH/SVD-Compen/tree/62ce1bea2fece084e359615f21ec8225e5bb0fde)

Given a pretrained decoder and calibration text, Decomper replaces some linear weights with low-rank factors and learns additive output vectors. Each vector has one entry per output channel. The objective is to align hidden states after the nonlinear operations in transformer blocks, including errors inherited from earlier blocks.

**Execution path and blockers.** The README identifies the launcher and warns of hard-coded data paths. [README.md, L15–L23](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/README.md#L15-L23) [README.md, L33–L42](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/README.md#L33-L42) At `ptq/codebases/git-clones/xinhaoH/SVD-Compen/62ce1bea2fece084e359615f21ec8225e5bb0fde` the sole active shell command selects OPT-13B.

[playground.sh, L3–L5](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground.sh#L3-L5)

```bash
# CUDA_VISIBLE_DEVICES="0" python playground_llama.py --model="/data/llama-2/Llama-2-7b-hf"

CUDA_VISIBLE_DEVICES="0" python playground_opt.py --model="/data/opt-13b"
```

[playground_opt.py, L13–L14](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L13-L14)

```python
import utils
from training_svd_llm_bias import Helper
```

No `training_svd_llm_bias` module is present in the pinned tree. The supplied class lives in [helper.py, L18–L37](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/helper.py#L18-L37) and the alternative Llama driver imports it directly. [playground_llama.py, L13–L14](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_llama.py#L13-L14) The following OPT trace distinguishes the driver's intended sequence from the behavior of that local helper. A second obstacle is the incompatible teacher cache names in step 3. Neither issue was patched or tested by running the code.

## 1. Allocate the ranks of the projections

**Main body.** [§3.1, Eq. 1, p. 2](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=2) and [Eqs. 2–3, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=4) describe approximation residuals and their propagation through later blocks. [§4, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=5) leaves detailed implementation choices to the appendix.

**Appendix.** [Appendix C, p. 11](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=11) specifies Fisher-proportional allocation and excludes the initial and terminal layers.

**Released code.** OPT loads a BF16 model with eager attention and reads a precomputed Fisher file. It skips indices 0, 1, 38 and 39 for OPT-13B, averages each projection's Fisher values and normalizes within separate attention and feed-forward pools. [playground_opt.py, L46–L66](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L46-L66) [playground_opt.py, L92–L135](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L92-L135) The utility that accumulates squared gradients uses a different OPT cache filename. The launcher assumes the requested file already exists. [utils.py, L129–L143](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/utils.py#L129-L143) [utils.py, L186–L195](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/utils.py#L186-L195) [utils.py, L218–L224](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/utils.py#L218-L224)

For weight $W\in\mathbb R^{m\times n}$, two rank-$k$ factors use $k(m+n)$ entries. The driver sums break-even ranks $\lfloor mn/(m+n)\rfloor$ per pool and allocates 70% of each total by the normalized Fisher shares. [playground_opt.py, L137–L158](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L137-L158)

[playground_opt.py, L166–L170](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L166-L170)

```python
        suffix = key.split('.')[-1]
        if suffix in mlp_proj_list:
            desired_rank = int(target_mlp_k * value) // 32 * 32
            if desired_rank >= (m * n) / (m + n):
                desired_rank = 0
```

Both pools round down to multiples of 32. A zero rank is a sentinel for retaining the original projection, whether it arose by rounding down or by crossing break-even. The reported fraction uses an explicit parameter tally, so 0.7 need not be the retained fraction of the entire model. [playground_opt.py, L175–L197](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L175-L197) [playground_opt.py, L200–L209](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L200-L209) [playground_opt.py, L304–L314](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L304-L314)

## 2. Build the low-rank starting point

**Main body.** [§3.2, Eqs. 4–5 and Proposition 3.1, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=4) starts from a decomposed $W_r$ with residual $R=W-W_r$. For a single linear map the optimal constant correction is $R\mu$ for input mean $\mu$. The remaining expected squared error is $\operatorname{tr}(R\Sigma R^\top)$. The paper then moves to a learned block objective.

**Appendix.** [Appendix C, p. 11](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=11) specifies an activation-weighted SVD using a Cholesky factor $L$ of the input second moment.

**Released code.** The OPT driver requests 256 WikiText-2 training prompts of 2,048 tokens, decodes them, then retokenizes them through a generation pipeline. The local helper installs hooks during this pass. They accumulate a full FP32 Gram matrix for sequences longer than one. [playground_opt.py, L212–L229](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L212-L229) [utils.py, L24–L48](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/utils.py#L24-L48) [helper.py, L30–L34](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/helper.py#L30-L34) [hook.py, L94–L122](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/hook.py#L94-L122)

[hook.py, L79–L88](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/hook.py#L79-L88)

```python
    def forward_hook_get_XXT(layer_idx, name, module, inp, out):
        inp = inp[0].detach().float()
        if inp.dim() == 2:
            inp = inp.unsqueeze(0)
        if inp.shape[1] > 1:
            adds = torch.matmul(inp.transpose(1,2), inp)
            adds_sum = torch.sum(adds, dim=0).cpu()
            
            raw_scaling_diag_matrix = getattr(module, f'raw_scaling_diag_matrix_{layer_idx}')
            raw_scaling_diag_matrix += adds_sum
```

For token rows $X$, the hook uses $X^\top X$ without dividing by token count. In the nonsingular case a common positive scaling cancels after unwhitening. If factorization fails, the driver shifts the Gram diagonal using its smallest eigenvalue. It separately retries an inverse after adding a small diagonal to $L$. [playground_opt.py, L239–L276](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L239-L276)

The reduced SVD is $WL=U\Sigma V^\top$. The driver caches $U$, the singular values and $V^\top L^{-1}$, then retains the leading $k$ components. [playground_opt.py, L278–L310](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L278-L310) [utils.py, L72–L89](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/utils.py#L72-L89)

[utils.py, L84–L85](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/utils.py#L84-L85)

```python
    u=(svd_u @ sqrt_s).T
    v=(sqrt_s @ svd_v).T
```

These files contain transposes. The local helper transposes them back, then registers BF16 buffers. In mathematical order the first map is $\sqrt{\Sigma_k}V_k^\top L^{-1}$ and the second is $U_k\sqrt{\Sigma_k}$. [helper.py, L154–L174](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/helper.py#L154-L174)

## 3. Build the teacher targets before installing the factors

**Main body.** [§3.2, Eq. 6, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=4) and [its explanation on p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=5) compare the compressed block output to the original block output on the same example. The student receives the drifted output of the preceding student block.

**Released code.** A second WikiText-2 loader requests 2,400 examples of up to 256 tokens in groups of four. It can reuse a disk cache. The driver overrides the earlier output directory with `'xxx'`, clears the exclusion list and captures decoder outputs while the original projections are still installed. [playground_opt.py, L318–L345](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L318-L345) [utils.py, L91–L126](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/utils.py#L91-L126)

[playground_opt.py, L348–L352](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L348-L352)

```python
        torch.save(sample_data, os.path.join(hidden_states_dest, f"{sample_cnt}.pth"))
        print(f"{sample_cnt} saved.")
        sample_cnt += 1
        if sample_cnt > 512:
            break
```

[playground_opt.py, L445–L450](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L445-L450)

```python
            label_sample_data = torch.load(os.path.join(hidden_states_dest, f"{sample_cnt}_hidden_staes.pth"))
            for l in skipped_layers:
                label_sample_data.pop(f'{l}')
            
            sample_cnt += 1
            assert pred_sample_data.keys() == label_sample_data.keys()
```

The writer uses `0.pth` where the reader expects `0_hidden_staes.pth`. Thus the first teacher file produced by this driver cannot satisfy its own training read in an initially empty directory. The stop condition also permits 513 saved batches while the optimizer uses at most 512. That optimization slice corresponds to 2,048 examples if all groups are full, matching [Appendix C, p. 11](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=11).

The separate Llama driver imports the local helper, requests 2,048 examples in batches of four and uses matching cache names. It selects decoder targets by rank eligibility and includes `model.norm`. Its norm hook uses `out[0]` even on the tensor output of the norm, selecting the first batch element there. [playground_llama.py, L309–L350](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_llama.py#L309-L350) [playground_llama.py, L418–L443](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_llama.py#L418-L443)

## 4. Install a trainable output vector on each compressed map

**Main body.** [§3.2, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=5) describes deployment by adding $c$ to an existing bias $b$.

**Released code.** For each selected OPT projection with factor files, the driver initializes a zero vector with the output dimension. It retains the master parameter for AdamW and attaches a BF16 cast to the module. [playground_opt.py, L356–L390](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L356-L390)

[playground_opt.py, L380–L385](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L380-L385)

```python
                if params_init:
                    bias_dim = model.config.ffn_dim if suffix in ["fc1"] else model.config.hidden_size
                    params = torch.nn.Parameter(torch.zeros(bias_dim), requires_grad=True)
                    setattr(module, f"{suffix}_bias", params.to(torch.bfloat16))
                    params_bias_init.append(params)
                    params_bias_init_name_list.append(f'{layer_idx}-{suffix}')
```

The two `False` arguments to `apply_to_model` control `use_trunc` and `use_bias`. The separate `optim_bias` keyword defaults to true in the local helper. It installs custom OPT forwards and deletes compressed original projection modules. [playground_opt.py, L401–L408](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L401-L408) [helper.py, L36–L37](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/helper.py#L36-L37) [helper.py, L159–L181](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/helper.py#L159-L181) [hook.py, L780–L818](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/hook.py#L780-L818)

[hook.py, L472–L479](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/hook.py#L472-L479)

```python
    tmp = torch.nn.functional.linear(input, A)
    if tmp.device != B.device:
        B = B.to(tmp.device)
    if b is not None:
        b = b.to(tmp.device)
        res = torch.nn.functional.linear(tmp, B, b)
    else:
        res = torch.nn.functional.linear(tmp, B)
```

The second linear call receives the learned vector directly, including for attention Q/K/V, the attention output and the two feed-forward matrices. [hook.py, L523–L530](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/hook.py#L523-L530) [hook.py, L583–L598](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/hook.py#L583-L598) [hook.py, L680–L685](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/hook.py#L680-L685) [hook.py, L743–L760](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/hook.py#L743-L760) In this helper the vector starts at zero and replaces the bias of a deleted projection. There is no explicit addition of the original OPT bias to $c$. Learning a replacement offset can also absorb the old bias. The bias-free Llama case has no old bias to recover. [hook.py, L306–L312](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/hook.py#L306-L312)

## 5. Compare the optimization order with the stated blockwise procedure

**Main body.** [§3.2, Eq. 6, pp. 4–5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=4) minimizes block reconstruction error while keeping pretrained weights and decomposition factors fixed.

**Appendix.** [Appendix B, p. 11](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=11) and [Algorithm 1, p. 12](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=12) place the block loop outside the batch loop, finishing one block before proceeding to the next.

**Released code.** OPT creates one AdamW optimizer for all selected bias parameters, sets weight decay 0.001 and learning rate 0.005, and configures a cosine schedule for 512 updates. The entire student runs on each batch. Hooks gather the outputs of all decoder blocks. [playground_opt.py, L393–L398](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L393-L398) [playground_opt.py, L416–L443](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L416-L443)

[playground_opt.py, L451–L454](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L451-L454)

```python
            batch_loss = 0
            for layer_idx in label_sample_data.keys():
                layer_loss = torch.nn.functional.mse_loss(pred_sample_data[layer_idx].float(), label_sample_data[layer_idx].float())
                batch_loss += layer_loss
```

[playground_opt.py, L461–L466](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L461-L466)

```python
            adw_optim.zero_grad()
            batch_loss.backward()
            adw_optim.step()
            
            # update module bias param
            set_model_param_bias_opt(model, params_bias, False)
```

Each term averages over the entries of its hidden tensor. The code sums those terms before a single backward call, allowing gradients from deeper outputs to affect earlier biases through the student. The bias list is the only parameter set passed to AdamW. This is joint fitting of multiple block objectives. The Llama driver follows the same loss and step order. [playground_llama.py, L414–L456](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_llama.py#L414-L456)

## 6. Distinguish the selected parameters from the evaluated model

**Main body.** [§3.2, pp. 5–6](https://raw.githubusercontent.com/mlresearch/v306/main/assets/huang26q/huang26q.pdf#page=5) motivates low deployment overhead from including the learned vector in the linear operation. The two-factor helper above indeed supplies it as the second projection's bias.

**Released code.** OPT periodically evaluates WikiText-2 test perplexity and copies the best bias list. The utility averages per-window losses before exponentiation, so a short final window has equal weight. [playground_opt.py, L469–L477](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L469-L477) [utils.py, L580–L606](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/utils.py#L580-L606)

[playground_opt.py, L482–L487](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L482-L487)

```python
    torch.save(best_params_bias, f'/data/{model_name}_{target_rate}_{Epoch_Num}_{ablation_sample_cnt}_params_bias.pth')
    print(f'Beast params saved')
    
    # Evaluate perplexity
    ppl = utils.eval_ppl(model, tokenizer)
    print('ppl: ', ppl)
```

The save call serializes the selected parameter list. The subsequent perplexity and task evaluations use the current in-memory model without reinstalling that list. They need not refer to the selected iterate. The factor files and custom forward logic are separate from the bias file. [playground_opt.py, L490–L503](https://github.com/xinhaoH/SVD-Compen/blob/62ce1bea2fece084e359615f21ec8225e5bb0fde/playground_opt.py#L490-L503)

**Verification boundary.** Source and excerpts were inspected statically. The helper import, required external files and mismatched OPT cache names prevent treating this as a verified end-to-end command. Checkpoint reload, accuracy and inference cost remain unmeasured.
