# 097 · Understanding and Minimising Outlier Features in Transformer Training

[NeurIPS 2024 manuscript](https://proceedings.neurips.cc/paper_files/paper/2024/file/986292a930c3692168b177a770025ab3-Paper-Conference.pdf) · [Local manuscript text](https://proceedings.neurips.cc/paper_files/paper/2024/file/986292a930c3692168b177a770025ab3-Paper-Conference.pdf) · [bobby-he/simplified_transformers at `8d4ea7965f61c61259123a37ff06cdef636845c0`](https://github.com/bobby-he/simplified_transformers/tree/8d4ea7965f61c61259123a37ff06cdef636845c0)

This study changes training to reduce persistent high-energy channels. One question is whether the outlier-protected block implements the proposed intervention. A second is what the field named `kurtosis` measures. The answer to the second question depends on both the tensor entering the statistic and the variance convention.

## 1. Choose a block and turn on measurement

**Main body.** [§2, p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/986292a930c3692168b177a770025ab3-Paper-Conference.pdf#page=3) describes a default width of 768, six layers and next-token prediction on CodeParrot. [§3, Fig. 3 and p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/986292a930c3692168b177a770025ab3-Paper-Conference.pdf#page=5) specify an outlier-protected (OP) block with reduced branch gains, attention entropy regulation and optional MLP scaling.

**Release.** The repository supports two papers ([README.md L3–3](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/README.md#L3-L3)). The example for the older architecture uses 18 layers ([README.md L26–41](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/README.md#L26-L41)). The link to the OP preset is at [README.md L45–50](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/README.md#L45-L50). A combination that selects it and matches the newer paper's default depth is `python run_clm.py model=op model.n_layer=6 report_outliers=true`. This is a reconstructed configuration, with the remaining settings left at their repository defaults. The base is actually 12 layers with pre-RMSNorm, and measurement is off.

[simplified_transformers/config/model/default.yaml L4–10](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/config/model/default.yaml#L4-L10)

```yaml
n_embd: 768
n_layer: 12
n_head: 12
norm_type: rmsnorm
norm_position: pre
qk_norm_type: none
dot_norm_type: none
```

[simplified_transformers/config/config.yaml L7–11](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/config/config.yaml#L7-L11)

```yaml
report_gains: false
report_attn_entropy: false
report_outliers: false
num_token_mult: 1
use_wandb: true
```

The launcher shuffles and selects 100,000 training records and 2,000 validation records, using sequences of length 128 ([run_clm.py L23–48](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/run_clm.py#L23-L48), [run_clm.py L49–73](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/run_clm.py#L49-L73)). It passes the measurement flag as `output_hidden_states` to GPT-2 ([run_clm.py L75–92](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/run_clm.py#L75-L92)). After constructing the model it updates the configuration, then converts the stack ([run_clm.py L94–132](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/run_clm.py#L94-L132)). Conversion constructs fresh blocks and replaces `transformer.h`. This is an architecture for training from initialization, with the surrounding GPT-2 modules left in place ([simplified_transformers/model_utils.py L33–41](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L33-L41), [simplified_transformers/model_utils.py L60–62](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L60-L62)).

## 2. Follow the residual stream

**Main body.** In [§3, p. 5](https://proceedings.neurips.cc/paper_files/paper/2024/file/986292a930c3692168b177a770025ab3-Paper-Conference.pdf#page=5), the residual gain is of order inverse square root of depth. The QK-Norm option controls the logits even after ordinary sub-block normalization is removed.

[simplified_transformers/config/model/op.yaml L6–10](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/config/model/op.yaml#L6-L10)

```yaml
mlp_block_resid_gain: 0.2 # Change for different depths: O(1/sqrt(depth))
attn_block_resid_gain: ${model.mlp_block_resid_gain}

norm_type: none
qk_norm_type: rmsnorm
```

The YAML ties both gains to a constant 0.2. Changing `n_layer` leaves it fixed. Unit skip gains, frozen gain parameters and sequential execution come from [simplified_transformers/config/model/default.yaml L17–22](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/config/model/default.yaml#L17-L22), [simplified_transformers/config/model/default.yaml L38–43](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/config/model/default.yaml#L38-L43) and [simplified_transformers/config/model/default.yaml L61–62](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/config/model/default.yaml#L61-L62). In the constructor the gain becomes a parameter, but its gradient flag follows the preset, and inclusion of each skip is a separate Boolean ([simplified_transformers/model_utils.py L99–119](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L99-L119)).

[simplified_transformers/model_utils.py L82–89](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L82-L89)

```python
        elif config.norm_type == "none":
            # always use LN in first layer to normalise input activation norms.
            self.ln_1 = (
                nn.Identity()
                if layer_idx > 0
                else nn.LayerNorm(hidden_size, eps=config.layer_norm_epsilon)
            )
            self.ln_2 = nn.Identity()
```

There is an exception at depth zero. Because the position is `pre`, the first skip holds the original embedding stream, while attention sees its LayerNorm output ([simplified_transformers/model_utils.py L135–149](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L135-L149)). For later blocks that normalization is identity. Write $N_0$ for this first LayerNorm and $N_i=I$ for $i>0$. The serial branch computes

$$
u=x+0.2\,A(N_i(x)),\qquad y=u+0.2\,M(u).
$$

[simplified_transformers/model_utils.py L162–166](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L162-L166)

```python
        else:
            # Attention residual connection
            hidden_states = self.attn_block_resid_gain * attn_output
            if self.add_attn_skip:
                hidden_states += self.attn_block_skip_gain * skip_branch
```

[simplified_transformers/model_utils.py L171–181](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L171-L181)

```python
            skip_branch = hidden_states

            if self.norm_position == "pre":
                hidden_states = self.ln_2(hidden_states)

            feed_forward_hidden_states = self.mlp(hidden_states)

            # MLP residual connection
            hidden_states = self.mlp_block_resid_gain * feed_forward_hidden_states
            if self.add_mlp_skip:
                hidden_states += self.mlp_block_skip_gain * skip_branch
```

The named QK operation has a different axis from the stream normalization. The code constructs two learned scales of head width ([simplified_transformers/model_utils.py L280–288](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L280-L288)), splits the projections into heads and then normalizes the last axis of Q and K separately. V keeps its projected values.

[simplified_transformers/model_utils.py L434–439](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L434-L439)

```python
        query = self._split_heads(query, self.num_heads, self.head_dim)
        key = self._split_heads(key, self.num_heads, self.head_dim)
        value = self._split_heads(value, self.num_heads, self.head_dim)

        query = self.q_norm(query)
        key = self.k_norm(key)
```

[simplified_transformers/model_utils.py L25–30](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L25-L30)

```python
    def forward(self, x):
        norm_x = x.norm(2, dim=-1, keepdim=True)
        rms_x = norm_x * self.d ** (-1.0 / 2)
        x_normed = x / (rms_x + self.eps)

        return self.scale * x_normed
```

Thus epsilon is added to the RMS after taking the norm, and logits consume the modified vectors ([simplified_transformers/model_utils.py L342–351](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L342-L351)). The value product then uses the attention matrix ([simplified_transformers/model_utils.py L380–401](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L380-L401)). The MLP expands to four times the width, applies leaky ReLU with slope zero and projects back ([simplified_transformers/config/model/default.yaml L55–59](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/config/model/default.yaml#L55-L59), [simplified_transformers/model_utils.py L467–480](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L467-L480), [simplified_transformers/model_utils.py L485–492](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/model_utils.py#L485-L492)). There is no distinct scalar multiplication between its input projection and nonlinearity on this path. The optional input rescaling and the residual multiplier have different locations.

## 3. Resolve the logged kurtosis

**Main body.** For a token-by-width matrix $X$, [Eq. 1 and footnote 3, p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/986292a930c3692168b177a770025ab3-Paper-Conference.pdf#page=3) take $a_j=\operatorname{mean}_t X_{tj}^2$ and $K(X)=\operatorname{mean}_j a_j^2/(\operatorname{mean}_j a_j)^2$. The definition uses uncentered inputs. [§4, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/986292a930c3692168b177a770025ab3-Paper-Conference.pdf#page=6) identifies the diagonal of the feature Gram matrix with these energies after a global normalization.

**Release.** The training loss is taken directly from the model. Diagnostics run under `no_grad` when the global step is divisible by 100 and the reporter includes W&B ([simplified_transformers/train_utils.py L68–84](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/train_utils.py#L68-L84)). Turning off W&B also bypasses this branch, even when hidden states were requested. The logger iterates over the returned hidden states by index.

[simplified_transformers/train_utils.py L130–137](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/train_utils.py#L130-L137)

```python
                if self.args.report_outliers:
                    for i, hidden_states in enumerate(outputs["hidden_states"]):
                        x = hidden_states # (Batch, Seqlen, Width)

                        # Centre across width (optional)
                        x = x - x.mean(dim=-1, keepdim=True)

                        x_rms = (x**2).mean().sqrt() + 1e-8
```

[simplified_transformers/train_utils.py L140–147](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/train_utils.py#L140-L147)

```python
                        # Normalise and Flatten
                        flat_x = x.view(-1, x.shape[-1]) / x_rms # (Batch * Seqlen, Width)
                        bs, dim = flat_x.shape
                        
                        # Feature Gram Statistics
                        feat_gram = flat_x.T @ flat_x / bs
                        feat_rms_vec = torch.diag(feat_gram)
                        to_report[f"hidden_states.{i}.kurtosis"] = feat_rms_vec.var()
```

The comment calls centering optional, but the subtraction runs unconditionally. Let $Y$ be the token-wise centered input, $m=\operatorname{mean}_{tj}Y_{tj}^2$ and $r=\sqrt m+10^{-8}$. For nonzero $m$, the diagonal contains channel **mean squares** divided by $r^2$. Its mean is $m/r^2$. The call to `var()` has no explicit correction. With sample variance across $d>1$ features the logged quantity is

$$
V=\frac{d}{d-1}\left(\frac{m}{r^2}\right)^2\bigl(K(Y)-1\bigr).
$$

The README's additive correction ([README.md L45–48](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/README.md#L45-L48)) describes the population-variance identity with exact normalization. The multiplicative correction is small at width 768 for ordinary scales. The change from $X$ to $Y$ can affect the statistic even with exact arithmetic. If centering annihilates the input, the logged diagonal is zero with a representable epsilon, while the centered moment ratio is undefined.

**Independent check.** For a single token $(4,2,2,2)$, $K(X)=76/49$, whereas $Y=(1.5,-0.5,-0.5,-0.5)$ gives $K(Y)=7/3$. Ignoring epsilon, the normalized diagonal is $(3,1/3,1/3,1/3)$ and $V=16/9$. On a separate CPU PyTorch 2.8 installation, a float64 check with the epsilon gave 1.777777696. The release pins PyTorch 2.0.0 ([requirements.txt L1–4](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/requirements.txt#L1-L4)). For $(1,0)$ the input statistic is 2 and the centered features have equal magnitudes, giving zero variance. These are checks of the reduction, independent of training.

## 4. Separate the other measurements from the objective

[Eq. 2, p. 3](https://proceedings.neurips.cc/paper_files/paper/2024/file/986292a930c3692168b177a770025ab3-Paper-Conference.pdf#page=3) permits aggregating the token-wise ratio of the largest to median absolute coordinate by a mean. Here the input is again the centered tensor. No floor is applied to a zero median.

[simplified_transformers/train_utils.py L172–178](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/train_utils.py#L172-L178)

```python
                        # Max Median Ratio
                        x_abs = torch.abs(x)
                        maxs = x_abs.max(2, keepdims=True)[0]
                        medians = x_abs.median(2, keepdims=True)[0]
                        to_report[f"hidden_states.{i}.max_median_ratio"] = (
                            maxs / medians
                        ).mean()
```

The feature and token off-diagonal diagnostics remove each Gram diagonal and reduce separately ([simplified_transformers/train_utils.py L149–170](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/train_utils.py#L149-L170)), matching the two axes in [Eq. 4, p. 6](https://proceedings.neurips.cc/paper_files/paper/2024/file/986292a930c3692168b177a770025ab3-Paper-Conference.pdf#page=6). A log entry belongs to one hidden state in a particular call. It is not itself the after-training average across layers in [§6, pp. 9–10](https://proceedings.neurips.cc/paper_files/paper/2024/file/986292a930c3692168b177a770025ab3-Paper-Conference.pdf#page=9). After logging, the trainer returns the original model loss ([simplified_transformers/train_utils.py L180–182](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/train_utils.py#L180-L182)).

## 5. What reaches the checkpoint

[§5, p. 8](https://proceedings.neurips.cc/paper_files/paper/2024/file/986292a930c3692168b177a770025ab3-Paper-Conference.pdf#page=8) discusses changing the optimizer and the basis of its updates. The training configuration includes an optimizer name and an Adam epsilon of $10^{-8}$ ([simplified_transformers/config/train/train.yaml L4–11](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/config/train/train.yaml#L4-L11)). The launcher forwards the epsilon but does not forward the YAML `optim` key to `TrainingArguments` ([run_clm.py L140–158](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/run_clm.py#L140-L158)). The custom trainer excludes norms and biases from its decay set, separates trainable gains with zero decay and asks the underlying Trainer to select the optimizer from its arguments ([simplified_transformers/train_utils.py L15–34](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/train_utils.py#L15-L34), [simplified_transformers/train_utils.py L36–59](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/simplified_transformers/train_utils.py#L36-L59)). Editing only the YAML name does not select SOAP here.

[run_clm.py L152–157](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/run_clm.py#L152-L157)

```python
        learning_rate=cfg.train.learning_rate,
        save_steps=10000,
        fp16=True,
        report_to="wandb" if cfg.use_wandb else "none",
        adam_epsilon=cfg.train.adam_epsilon,
        max_grad_norm=cfg.train.max_grad_norm,
```

The launcher requests periodic checkpoints and ends at `trainer.train()` ([run_clm.py L160–178](https://github.com/bobby-he/simplified_transformers/blob/8d4ea7965f61c61259123a37ff06cdef636845c0/run_clm.py#L160-L178)). [§6, p. 9](https://proceedings.neurips.cc/paper_files/paper/2024/file/986292a930c3692168b177a770025ab3-Paper-Conference.pdf#page=9) instead specifies OPT-125M with BookCorpus and Wikipedia for the downstream W8A8 comparison, with sampled calibration subsets. The inspected training path neither estimates those integer ranges nor supplies the corresponding quantized reload. It provides an OP block and diagnostics for CodeParrot. No training, checkpoint reload or W8A8 experiment was run.
