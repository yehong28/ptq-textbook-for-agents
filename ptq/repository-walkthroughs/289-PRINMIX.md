# 289 · Principled SVD-based Delta Compression via Quantization Error Minimization

[ICML 2026 manuscript](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf) · [Local manuscript text](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf) · [sustech-nlp/PrinMix at `9aea342d4b55d75bf5928941b051d00428f99a9c`](https://github.com/sustech-nlp/PrinMix/tree/9aea342d4b55d75bf5928941b051d00428f99a9c)

## Resolve the allocation problem

[Algorithm 1, p. 3](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf#page=3) compresses a task delta rather than the common base. Each singular component gets its own choice of precision. The objective is the sum of estimated output errors under a storage constraint. A rank can disappear entirely, and two adjacent ranks need not get the same precision.

The public launcher takes model paths, two artifact paths, a configuration, a seed and a device ([scripts/run_quant.sh L6–18](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/scripts/run_quant.sh#L6-L18)). It runs the decomposition and compression stages only when their respective files are absent. Reusing the compressed file also bypasses the allocation search after a configuration change.

[scripts/run_quant.sh L20–34](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/scripts/run_quant.sh#L20-L34)

```bash
if [[ ! -f "$saved_delta_path" ]]; then
  python ./load_delta.py --use_svd \
                         --fintuned_model $fintuned_model \
                         --base_model $base_model \
                         --save_path $saved_delta_path \
                         --device cuda:0
fi

if [[ ! -f "$save_compressed_delta_path" ]]; then
  python ./quant.py  $fintuned_model "c4" \
                      --saved_delta_path $saved_delta_path \
                      --save_compressed_delta_dir $save_compressed_delta_path \
                      --seed $seed \
                      --config $configPath 
fi
```

This trace uses the supplied `PrinMix.yaml`, distinct from the fixed Delta-CoMe configuration in the same directory.

[config/PrinMix.yaml L1–18](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/config/PrinMix.yaml#L1-L18)

```yaml
true_sequential: true
act_order: false
groupsize: 128
find_fusion: true
use_async_find: true
update_U: true
quant: true
bits: 
  - 8
  - 7
  - 6
  - 5
  - 4
  - 3
  - 2
  - 0
batch_size: 8
perchannel: true
```

The parser sets the nominal target to one bit per original matrix element, the rank-weight exponent parameter to one and the maximum number of precision choices to four ([utils/utils.py L100–111](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/utils/utils.py#L100-L111)). It loads the supplied configuration, with a separate batch-size adjustment for Llama-3 ([utils/utils.py L114–122](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/utils/utils.py#L114-L122)). Calibration uses C4 and defaults to 128 samples ([utils/utils.py L59–64](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/utils/utils.py#L59-L64)). The shared-width branch applies because neither side has a fixed override.

## Construct the right-factor error table

The decomposition stage filters two-dimensional attention and MLP weights, subtracts the base and performs a float SVD ([load_delta.py L74–79](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/load_delta.py#L74-L79), [load_delta.py L81–99](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/load_delta.py#L81-L99)). The rank argument defaults to no truncation ([load_delta.py L105–109](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/load_delta.py#L105-L109)). The compression stage can read a previously computed per-layer plan. Without one it collects projection inputs for the right factor ([quant.py L507–541](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L507-L541)).

[quant.py L173–180](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L173-L180)

```python
            if self.quant_type == "V":
                
                if index is None:
                    self.gptq.weights = self.S_total
                else:
                    self.gptq.weights = self.S_total[index]
                for i in range(x.shape[0]):
                    self.gptq.add_batch(x[i].data, x[i].data, index) #[seq, dim] 
```

The release stores singular vectors in columns. The right operand passed into quantization has one row per rank. Calibration accumulates a second-moment matrix from projection inputs ([gptq.py L110–150](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/gptq.py#L110-L150)). [Equations 4–5, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf#page=4) separate a rank weight from the change induced by quantizing that row.

[gptq.py L301–310](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/gptq.py#L301-L310)

```python
    def get_quant_loss(self, blocksize=128, percdamp=.01, groupsize=-1, actorder=False, name='', quants=torch.arange(0,9), sym=True, compute_u_loss=False, c: float=1.0, perchannel = True) -> Tuple[torch.Tensor]:
        weights = self.weights.float().clone()
        origin_W = self.layer.V.data.T.clone()

        # self.layer.to("cpu")
        assert weights is None or (isinstance(weights, torch.Tensor) and weights.dim() == 1 and weights.size(0) == origin_W.shape[0])
        if weights is not None:
            weights = weights.pow(2 * c).unsqueeze(0)
        else:
            weights = torch.ones(origin_W.size(0), dtype=torch.float32, device=self.dev).unsqueeze(0)
```

With the default exponent a singular value of three multiplies its row error by nine. This leaves room for a smaller singular component to receive more bits if those bits reduce its reconstruction error sufficiently.

The search adjusts dead coordinates and adds diagonal damping before computing the upper Cholesky factor of the inverse ([gptq.py L324–339](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/gptq.py#L324-L339)). The YAML disables activation ordering. For nonzero widths the simulation fits grids in groups and rounds one column at a time. A zero-bit candidate replaces the column by zero.

[gptq.py L365–378](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/gptq.py#L365-L378)

```python
                    w = W1[..., :, i] # [batch, output, input_i]
                    d = Hinv1[i, i]
                    qs = []
                    for idx, bit in enumerate(quants[bit_i:bit_i+batch_size]):
                        bit = int(bit)
                        if bit != 0:
                            if groupsize != -1:
                                if (i1 + i) % groupsize == 0:
                                    quantizer[bit].find_params(W[idx, :, (i1 + i):(i1 + i + groupsize)], weight=True)
                                    
                            q = quantizer[bit].quantize(w[idx].unsqueeze(1)).flatten()
                        else:
                            q = torch.zeros_like(w[idx])
                        qs.append(q)
```

The column innovation is propagated through the rest of the block and then to trailing blocks ([gptq.py L383–393](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/gptq.py#L383-L393)). The scorer takes the completed approximation and recomputes a quadratic error for the ordinary single-task case.

[gptq.py L396–402](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/gptq.py#L396-L402)

```python
            # new loss
            diff_Q = (origin_W.clone().unsqueeze(0) - Q) #[quant, r, input]


            # Hessian
            if len(self.HS) == 0:
                Losses = ((diff_Q @ clone_H) * diff_Q) # [quant, rank, input] [input, input] -> [quant, rank, input] 
```

[gptq.py L421–427](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/gptq.py#L421-L427)

```python
        all_loss = torch.cat(all_loss) # [quant, rank, input]
        quant_loss = all_loss.sum(dim=-1) # [quant, rank, input] -> [quant, rank]
        loss = quant_loss * weights # [quant, rank], [1, rank] 
        loss = loss.T # [quant, rank] -> [rank, quant]

        print("cost time(s):", time.time() - tick)
        return  loss, all_loss * weights.unsqueeze(-1), quant_loss
```

For right row error $e_i$ the sum over coordinates is $e_i H e_i^\top$. The supplied $H$ here includes the preceding numerical adjustments. The transpose makes each row of the resulting table correspond to a rank, with candidate widths along the other axis. Multi-task statistics use the separate branch at [gptq.py L403–411](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/gptq.py#L403-L411).

## Charge both vectors and limit distinct choices

[Section 3.2, Eq. 8, p. 5](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf#page=5) chooses one width per rank. In the shared-width case the right vector costs $b d_{\rm in}$ and the left costs $b d_{\rm out}$. Dividing by the number of entries in the original matrix makes the unit comparable across shapes.

[quant.py L566–575](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L566-L575)

```python
                            if args.u_bit is not None or args.v_bit is not None:
                                assert args.u_bit is not None, "not implement for v"
                                t = quants * in_s / in_s / out_s
                                t[1:] = t[1:] + args.u_bit * out_s / in_s / out_s 
                            else:
                                t = quants * (in_s + out_s) / in_s / out_s 
                            if args.use_async_find:
                                funs.append((k , pool.apply_async(UV_find_optimal, args=(loss.cpu().numpy(), t.cpu().numpy(), quants.cpu().numpy() ,args.v_target_bit, args.max_f))))
                            else:
                                layer_bits, pre_cols, cur_cols, count, compute_quant_loss = UV_find_optimal(loss.cpu().numpy(), t.cpu().numpy(), quants.cpu().numpy() , args.v_target_bit,  args.max_f)
```

The asynchronous call passes one projection's error table, costs, widths and target to the solver. The enclosing driver can override the target per projection ([quant.py L556–565](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L556-L565)). A common one-bit target across projections still gives separate solves. The model does not pool surplus budget across every matrix in this call.

[find_bits.py L10–16](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/find_bits.py#L10-L16)

```python
def UV_find_optimal(L: np.ndarray, t, quants: List[int], target_bit: float = 1.0, f_max: int=4) -> Tuple[List[int] , List[List[int]], List[List[int]], int, float]:
    x = cp.Variable((L.shape[0], L.shape[-1]),boolean=True)
    flag = cp.Variable((L.shape[-1]),boolean=True)
    obj = cp.Minimize(cp.sum(cp.multiply(L, x)))  
    cons=[cp.sum(x @ t) <= target_bit, cp.sum(x, axis = 1) == np.ones(L.shape[0])]  + [(flag - x[i] >= 0) for i in range(L.shape[0])]  + [cp.sum(flag) <= f_max]
    prob=cp.Problem(obj, cons)  
    prob.solve(solver='SCIP', verbose = False, scip_params = {"parallel/maxnthreads":64,"parallel/minnthreads":16,"limits/gap": 0, "limits/absgap": 0, "limits/time": 360})   # , "limits/maxsol": 1000, "limits/maxorigsol": 100
```

The Boolean array `x` has one row per singular rank, with row sum one. A shared flag must be on for each selected width. The flag sum limits the vocabulary of widths. The constraint includes the zero-width column. Selecting zero, two, three and eight therefore exhausts a four-width allowance, even though only three positive widths need materialized factors. The SCIP call also has a 360-second time limit. The retrieval of the solution at [find_bits.py L17–23](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/find_bits.py#L17-L23) does not by itself certify optimality after a time limit.

The grouping routine recovers indices per chosen width, omits zero, and merges only consecutive indices into half-open intervals ([find_bits.py L30–48](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/find_bits.py#L30-L48), [find_bits.py L50–70](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/find_bits.py#L50-L70)). Ranks 0 and 2 both assigned eight bits with rank 1 pruned yield two slices, not one slice spanning the gap.

[find_bits.py L39–48](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/find_bits.py#L39-L48)

```python
    pre_cols , cur_cols = [], []
    for idx, bit in enumerate(bits):
        if quants[bit] != 0:
            mask = max_indices == bit
            idxs = np.nonzero(mask)[0].tolist()
            starts , ends = merge_consecutive_blocks(idxs)
            pre_cols.append(starts)
            cur_cols.append(ends)
            return_bits.append(quants[bit])
    return np.array(return_bits), pre_cols, cur_cols, np.sum(counts)
```

## Apply the assignment and correct the left target

The actual quantizer runs the right side before the left ([quant.py L636–653](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L636-L653)). For a selected interval list it configures the current width, calls `fasterquant` and saves the factor state ([quant.py L707–723](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L707-L723)). The error updates inside [gptq.py L259–277](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/gptq.py#L259-L277) mimic the simulation. A consequential write happens inside a routine named `print_loss`, invoked at [gptq.py L293–299](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/gptq.py#L293-L299).

[gptq.py L163–166](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/gptq.py#L163-L166)

```python
        if self.quant_type == 'V':
            self.layer.V.data = q_weight.reshape(self.layer.V.data.T.shape).to(self.layer.V.data.dtype).T # origin
        else:
            self.layer.U.data = q_weight.reshape(self.layer.U.data.shape).to(self.layer.U.data.dtype)
```

The right branch then copies rounded columns back into their original positions ([quant.py L140–148](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L140-L148)). With the YAML's target correction enabled, the driver calls `update_U` after finishing the right factor ([quant.py L725–730](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L725-L730)).

[Equation 7, p. 4](https://raw.githubusercontent.com/mlresearch/v306/main/assets/xiong26k/xiong26k.pdf#page=4) minimizes the drift between the original product and a new left matrix multiplying the rounded right side. Let $A=U\Sigma V^\top$, $B=\Sigma\widehat V^\top$. Minimizing $\|(A-\widetilde U B)X\|_F^2$ gives $\widetilde U(BHB^\top)=AHB^\top$ for $H=XX^\top$. The code selects the original and modified columns at matching indices ([quant.py L218–236](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L218-L236)).

[quant.py L257–263](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L257-L263)

```python
        else:
            w = (origin_U * S @ origin_V.T)
            delta_w = w - (U * S @ V.T)
            loss = (delta_w @ H @ delta_w.T).trace()
            if not per_channel:
                left = origin_U * S @ origin_V.T @ H @ V * S
                right = S.unsqueeze(-1) * V.T @ H @ V * S
```

The separate `update_perchannel` option is off by default. Per-channel quantization in the YAML does not imply diagonal target correction. The full branch promotes the right matrix to double precision for Cholesky. A failed factorization triggers an eigenvalue-based shift ([quant.py L274–305](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L274-L305)), after which the inverse is applied and the result cast back.

[quant.py L305–320](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L305-L320)

```python
            right_inv = torch.cholesky_inverse(right)
            left = left.double()
        if inverse:
            if isinstance(cur_col, int):
                if per_channel:
                    self.U_total[:, pre_col:cur_col] =  (left * right_inv).to(dtype)
                else:
                    self.U_total[:, pre_col:cur_col] =  (left @ right_inv).to(dtype)
                now_u = self.U_total[:, pre_col:cur_col]
                
            elif isinstance(cur_col, (list, tuple)):
                if per_channel:
                    self.U_total.index_copy_(1, idxs, (left * right_inv).to(dtype))
                else:
                    self.U_total.index_copy_(1, idxs, (left @ right_inv).to(dtype))
                now_u = self.U_total.index_select(-1, idxs)
```

The left quantizer's curvature is transformed using the rounded right factor and singular values ([quant.py L104–105](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L104-L105), [gptq.py L94–107](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/gptq.py#L94-L107)). It therefore sees the inputs produced by the preceding approximation.

## Track the result through export

The left-side completion appends the matching left, right and singular-value blocks ([quant.py L127–139](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L127-L139)). After a layer finishes, its outputs become the next layer's calibration inputs. The selected intervals go into a per-layer YAML file.

[quant.py L733–744](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L733-L744)

```python
            for name in names:
                layer.get_submodule(name).clear()

        for j in range(0,args.nsamples, args.batch_size):
            inps[j:j+args.batch_size] = layer(inps[j:j+args.batch_size].to(dev), attention_mask=attention_mask, position_ids=position_ids,position_embeddings=position_embed)[0].to(inps.device)

        layers[i] = layer.cpu()
        del layer
        if args.find_fusion:
            from yaml import safe_dump
            with open(os.path.join(os.path.dirname(args.save_compressed_delta_dir) , "find_mixquant_config", f"layer {i}.yaml"), "w") as f:
                safe_dump(all_index_dict, f)
```

The default driver calls the delta saver with the separate `save_svd` flag ([quant.py L989–994](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L989-L994)). The ordinary exporter reconstructs the selected factor product at [quant.py L788–800](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L788-L800) and stores the base plus the result.

[quant.py L807–811](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/quant.py#L807-L811)

```python
                    compressed_delta[name + "." + subname + ".weight"] = (base + delta).to(torch.bfloat16)
    
    torch.save(compressed_delta, save_compressed_delta_dir)
    if save_svd and (index is None or index == 0):
        torch.save(tmp, os.path.join(os.path.dirname(save_compressed_delta_dir), "all_svd.pt"))
```

The shell then invokes the merge stage ([scripts/run_quant.sh L36–41](https://github.com/sustech-nlp/PrinMix/blob/9aea342d4b55d75bf5928941b051d00428f99a9c/scripts/run_quant.sh#L36-L41)). The reconstructed bfloat16 weights, optional factor artifacts and nominal budget of Eq. 8 answer different storage questions. This trace verifies the source path and objective. It leaves the solver status for any particular model, physical packed footprint and generation unverified.
