# LLM-FP4 and the exponent bias that moves a channel's grid

Local revision `0598c95c6a9214ef7df115abd7f02eceec307920` · [Paper](https://arxiv.org/abs/2310.16836v1) · [Format search](https://arxiv.org/pdf/2310.16836v1#page=4) · [Pre-shifted exponent bias](https://arxiv.org/pdf/2310.16836v1#page=5)

**Does a command ending in three exponent widths of two fix every layer to E2M1?** Those values initialize the search. A four-bit projection may finish with E3M0, E2M1 or E1M2. Weight and activation formats are selected separately. Even two E2M1 operands can disagree on the decoded value of a scalar because their exponent biases differ. Record the fitted formats, biases and channel axes before comparing this implementation with block-scaled FP4.

## From the launcher to a projection

The [7B script](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/complete_scripts/LLaMA-7B/FPQ.sh#L1-L5) asks for seven zero-shot tasks and passes `--quant_config FPQ_config_llama --qbits 4 4 4 2 2 2 --calib_size 32`. Its run name includes “baseline” even though the selected linear is the pre-shifted implementation. [The parser](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/main.py#L41-L49) interprets the six entries as total widths for weights, activations and embeddings, followed by their initial exponent widths. [The modifier](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/datautils.py#L21-L46) overwrites the configuration's eight-bit settings. Supply the explicit config because the parser default begins with `FPT` and the [config loader](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/datautils.py#L6-L14) looks for an exact file name.

[The evaluator](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/lm_eval/evaluator.py#L111-L148) requests C4 with seed zero, length 1,024 and the tokenizer identifier `huggyllama/llama-7b`, independently of the model argument. [The loader](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/datautils.py#L99-L139) uses one training shard and constructs a validation stream too. A document exactly 1,024 tokens long passes the length check but then gives an invalid random-start range. Verify sampled token IDs and the tokenizer when changing checkpoints.

[Wrapping](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/utils/net_wrap.py#L7-L50) reuses the original parameters of embeddings, attention projections, MLP linears and the language head. [The factory](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/configs/FPQ_config_llama.py#L29-L56) uses `FPPTQSLBatchingQuantLinear_fpq` for linears and the baseline class for the embedding. The evaluator imports an alternative attention routine but the shown path does not install it. Entries named QK and score-V in a configuration alone do not establish arithmetic changes to those products.

## What parallel calibration means here

[The calibrator](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/utils/quant_calib.py#L189-L255) puts the network in training mode, visits modules one at a time and replays all calibration samples for each. A [linear hook](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/utils/quant_calib.py#L166-L174) detaches inputs and outputs to CPU. With `sequential=False` the module returns to raw mode after fitting. Only after the last fit are all modules set to quantized forward. This explains the paper's independent raw targets despite repeated serial network executions. Check stochastic layers before assuming identical targets across replays.

For one 4,096-square projection with 32 windows of 1,024 tokens, the two caches together occupy 512 MiB at two bytes per scalar, before temporary concatenation. [The batching heuristic](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/quant_layers/fp_linear.py#L870-L884) estimates how many candidates fit within a fixed memory allowance and halves the sample batch until at least two candidates fit in parallel. This controls the candidate workload. It does not remove the raw CPU copies.

## Implement the grid without confusing bias and step

Each sign bit leaves `E + M = 3`. For magnitude maximum A, [initialization](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/quant_layers/fp_linear.py#L886-L950) uses

```text
b = 2ᴱ − 1 + log₂(2 − 2⁻ᴹ) − log₂(A)
```

For weights, A is the maximum absolute value per output row. For activations, A is a maximum per input channel over the captured tokens. The activation tensor interval t starts at the minimum channel bias. [The simulated forward](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/quant_layers/fp_linear.py#L988-L1024) uses the effective channel bias

```text
B = clamp(round(b), round(t), round(t)+2ᴱ−1) − round(t) + t
```

Here the stored zero point equals round(t) for the fitted interval. All channels share the same fractional offset and their integer shifts span at most `2ᴱ−1`. Weights instead use their fitted row biases directly. For either operand clip v to magnitude `(2−2⁻ᴹ) 2^(2ᴱ−1−B)`. The local step for nonzero clipped v is `2^(max(1,floor(log₂|v|+B))−M−B)`. [Rounding](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/quant_layers/fp_linear.py#L213-L232) divides by that step, rounds to nearest and multiplies back. Check zero maxima separately because the initialization takes a logarithm without an explicit positive floor.

Fix E2M1 and activation maxima (6,0.1875). Raw biases are (1,6). At t = 1, clipping the shifts gives effective biases (1,4). The maximum decoded magnitudes are (6,0.75), and the smallest steps are (0.5,0.0625). Two equal inputs of 0.09 decode to (0,0.0625). A single shared bias would lose both. Independent unconstrained biases would give a different second result. This example tests the initial grid before tuning.

## Audit the search and the artifact

[Three rounds](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/quant_layers/fp_linear.py#L1344-L1394) alternate weight interval, activation interval, weight format and activation format. Each bias grid is generated once with 101 points from 0.01 to 1.2 times its initialization. Both [weight trials](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/quant_layers/fp_linear.py#L1128-L1164) and [activation trials](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/quant_layers/fp_linear.py#L1233-L1279) slice only indices 0 through 99. The last multiplier scored is 1.1881. Weight intervals win per row, while the activation search varies one shared interval per format. [Weight](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/quant_layers/fp_linear.py#L1183-L1215) and [activation](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/quant_layers/fp_linear.py#L1306-L1340) format selection compare average output reconstruction errors with the other operand quantized. [Embedding selection](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/quant_layers/fp_embed.py#L331-L355) compares the table itself.

[`save_qparams`](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/utils/quant_calib.py#L259-L273) filters state keys for format, interval and activation bias information. [Evaluation-only loading](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/lm_eval/evaluator.py#L293-L315) initializes wrappers again and loads with `strict=False`. Compare all filtered keys and held-out projection outputs before and after reload. Then freeze formats and compare shared versus shifted activation biases, followed by a format-search ablation. [Execution uses floating linear operations](https://github.com/nbasyl/LLM-FP4/blob/0598c95c6a9214ef7df115abd7f02eceec307920/quant_layers/fp_linear.py#L91-L124) on simulated operands. No packed FP4 checkpoint size, hardware speedup or task scores follow from this source trace.

[Compare implementations](../formats.md) · [Check the arithmetic](../checks/formats.py)
