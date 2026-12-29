# SpinQuant learns a basis before GPTQ sees the weights

There are two precision choices in a SpinQuant run. One specifies the network whose loss teaches the rotation. The other specifies the network that gets evaluated. Two models advertised as W4A4KV4 can have seen quite different errors during training.

Static reading of revision `8f47aa3f00e8662caf1a484153920a07e5281c3a`. [Paper](https://arxiv.org/abs/2405.16406v4) · [README recipes](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/README.md#L46-L73)

## Reconstructing the comparison

The README initially illustrates training with three fours. Farther down it gives a different pair for the main joint weight and activation comparison. The following shows the latter with the script paths restored. The scripts contain placeholder directories that must refer to the same rotation file.

```text
bash scripts/10_optimize_rotation.sh meta-llama/Llama-2-7b 16 4 4
bash scripts/2_eval_ptq.sh meta-llama/Llama-2-7b 4 4 4
```

The [training launcher](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/scripts/10_optimize_rotation.sh#L8-L36) chooses BF16, eight processes, batch one per device, 2,048 positions, gradient checkpointing, 100 optimizer steps and initial learning rate 1.5. It sets asymmetric activation and KV grids. In this context 16 bypasses the low-bit weight quantizer. [Paper section 4.1](https://arxiv.org/abs/2405.16406v4) describes linear decay to zero. The script requests cosine decay. At one quarter of an idealized schedule without warmup the respective rates are 1.125 and about 1.280. The optimizer can cap both further.

The loader concatenates tokenized WikiText-2 training text into blocks, drops the normal trailing remainder and copies the IDs as labels. With eight devices and one step per batch, 100 steps correspond to 800 sequence slots, or 1,638,400 token positions. These counts alone cannot establish 800 distinct examples. The causal model rotates embeddings, undoes the residual rotation before the output head and computes next-token cross-entropy on shifted labels. [Data grouping](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/data_utils.py#L75-L103) · [Input transform](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/modeling_llama_quant.py#L1087-L1097) · [Head and loss](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/modeling_llama_quant.py#L1377-L1418)

## What the gradient can change

The code handles tied embeddings by cloning the output weight before transformation. It prepares the network, freezes existing parameters and only then creates FP32 rotation parameters. R1 is one shared hidden-width matrix. R2 is one head-width matrix per block, reused across heads in that block. The optimizer receives just these matrices. [Model setup](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/optimize_rotation.py#L30-L79) · [Optimizer inputs](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/optimize_rotation.py#L94-L123)

The most informative function is [QuantizeLinear.forward](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/quant_linear.py#L13-L56). The forward pass forms W R1 for projections reading the residual and R1ᵀ W for those writing back. For V it transposes the weight, reshapes the head coordinates together and multiplies them by R2. The output projection acts on head-sized slices of its input dimension. In full precision the paired changes cancel because attention combines tokens linearly within each head. They can change the range of coordinates presented to the quantizer. [Value input](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/modeling_llama_quant.py#L455-L465) · [Attention output](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/modeling_llama_quant.py#L532-L540)

QuaRot supplies the fixed Hadamard machinery. A transform on the gated MLP product must run online, paired with the [down-weight transform](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/apply_r3_r4.py#L24-L44). For low-bit keys, the [post-RoPE wrapper](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/apply_r3_r4.py#L76-L90) transforms both Q and K. In this release the value output and attention output projection input use head width for grouping. A change to the general activation group flag need not reach those sites. [Preparation and group overrides](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/main.py#L17-L87)

Changing the first 16 to 4 installs [round-to-nearest weight quantizers](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/rtn_utils.py#L18-L55). Each forward pass refits scales on detached rotated weights and rounds the actual differentiable weight. [Straight-through backward](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/quant_utils.py#L61-L84) passes the incoming derivative through even at clipping boundaries. This is a proxy gradient. A training-time four therefore introduces rounding error without differentiating through the GPTQ solve that follows later.

## A two-dimensional check on the optimizer

The optimizer operates on a transpose internally. It normalizes rows, attempts a QR retraction on a 1-in-101 random draw and forms the update from the **negative transposed gradient**. Its skew matrix W sets a cap of 1 divided by the largest absolute column sum plus epsilon. A predictor and five fixed-point steps approximate a Cayley update, then the code transposes back. [Optimizer defaults](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py#L86-L110) · [Step](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py#L136-L172) · [Cayley loop](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/train_utils/optimizer.py#L26-L39)

Consider the loss R[0,1] at a two-dimensional identity matrix, ignoring epsilon and QR. The gradient has its only 1 at [0,1]. The internal skew matrix has first row [0, 0.5] and second row [−0.5, 0]. After transposing back, the first-order change in the loss is −0.5 times the step. Testing orthogonality alone would miss a sign error. At a finite step also record the loss, effective step and norm of RᵀR − I.

There is a subtlety for anyone adding momentum. The code retrieves a state tensor, then rebinds the local V to a newly computed tensor. The final copy targets that local tensor. Inspect the actual persistent buffer after two steps before relying on a nonzero setting. The shipped call uses zero momentum, so this observation does not explain any published gap.

## The boundary at R.bin

[Rank zero saves](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/optimize_rotation.py#L126-L144) only entries matching the rotations, stripping the weight suffix. At width 4,096 with 32 blocks of head dimension 128, the FP32 payload is (4,096² + 32 × 128²) × 4 bytes, exactly **66 MiB**. A rotation file cannot by itself run inference. [Conversion](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/rotation_utils.py#L114-L147) loads that file once for R1 and again inside the loop for each R2. That gives 33 deserializations here. Operating-system caching can make physical I/O quite different.

The [evaluation launcher](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/scripts/2_eval_ptq.sh#L10-L30) requests one process and a batch of four. [Conversion and saving](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/main.py#L46-L89) use GPTQ by default, then install [runtime activation grids](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/eval_utils/main.py#L91-L146). The standard launcher supplies no output checkpoint. The [ExecuTorch example](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/scripts/32_eval_ptq_executorch.sh#L19-L27) takes a different branch with W4 groups of 32 and A8. Do not transfer its storage assumptions to the W4A4KV4 perplexity run.

The [evaluator](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/eval_utils.py#L95-L126) exponentiates the average shifted-token loss across [complete windows](https://github.com/facebookresearch/SpinQuant/blob/8f47aa3f00e8662caf1a484153920a07e5281c3a/utils/eval_utils.py#L32-L50). This measures simulated precision on fixed text. It supplies no timing of packed KV decode.

## An experiment that separates learning from initialization

Preserve the initial R1 and R2, then compare that exact draw, the 16/4/4 fit and the 4/4/4 fit with identical final GPTQ data, grids, order and evaluation tokens. Include an equal-budget search over random Hadamard draws. If learning only beats an arbitrary draw, the evidence supports choosing a basis carefully. Beating the search on held-out loss supports optimization itself.

For one 80 GB device, start with saved rotations and the 7B evaluation, or a reduced optimization run that tracks actual examples per update. The supplied training recipe uses eight processes. Its 70B counterpart uses sharding. The paper reports roughly 25 minutes for 7B rotation optimization and about 3.5 hours for 70B without specifying the hardware for those times. GPTQ, evaluation, seeds and ablations add work. No model run or training-time measurement was made here.

[Compare implementations](../calibration.md) · [Check the arithmetic](../checks/rotations.py)
