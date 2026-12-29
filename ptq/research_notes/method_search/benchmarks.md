# Which benchmark result is worth beating?

[239 transcribed task entries](task_scores.csv) · [39 reported and reconstructed averages](means.csv) · [Rebuild the tables](panels.py) · [Index](README.md)

The calculations below use published point estimates. No model evaluation, paired significance test or hardware measurement was performed. Printed precision labels are local to each paper. A lead under one published label does not establish a storage-matched win.

## The strongest surprise in the seven-task panel

[BitsMoE Table 3](https://arxiv.org/pdf/2606.00079#page=8) puts the nominal 2-bit Qwen3-30B-A3B-Base score at 64.29 against GEMQ's 61.49. The individual differences tell us what an improved algorithm might still recover.

| BitsMoE minus GEMQ | HS | ARC-E | MathQA | MMLU | OBQA | WinoGrande | GSM8K | Mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Points | −8.25 | −1.26 | +11.25 | +0.10 | −3.00 | −4.18 | +24.94 | **+2.80** |

BitsMoE wins three of seven. Omitting GSM8K makes the six-task difference **−0.89 points**. Thus GEMQ is an important reference for the likelihood-scored tasks even with the lower published mean. Keep all seven for the claim. The deletion is a sensitivity check chosen after reading the table. There are no per-example outputs here to determine whether these exact gaps transfer between harnesses. A model beating both by preserving the math gains and recovering HellaSwag would be interesting. Never tune directly on these items.

### Two concrete targets in the same paper

[Table 1](https://arxiv.org/pdf/2606.00079#page=7) and [Appendix A, evaluation protocol](https://arxiv.org/pdf/2606.00079#page=16) give the following results. Relative contributions use the unrounded arithmetic from displayed task cells.

| Model | 1.9 → 2.0 bits | 2.0 → 3.0 bits | 2.0 → FP16 | HellaSwag + MMLU + GSM8K share of the signed 2.0-to-FP16 gap |
|---|---:|---:|---:|---:|
| 30B Base | +2.21 | +6.28 | +7.32 | 73.7% |
| Next 80B Instruct | +0.47 | +2.30 | +2.71 | 77.0% |

At 30B, even 0.1 advertised bits separates reported means by over two points. At 80B, gaining one point on the 2.0 model would recover roughly **37%** of the gap to FP16. That is a substantial replication target. These are differences between complete models, with no assumption that gains interpolate linearly. Use the observed quantized baseline in each reproduction, account for all files and show the operating curve. [Packed layout and example configuration](route.md) · [Checkpoint storage](moe.md)

## A scalar result needs two different competitors

In [GSQ Table 1](https://arxiv.org/pdf/2604.18556#page=8), all rows below share the five-task panel of ARC-Challenge, ARC-Easy, HellaSwag, PIQA and WinoGrande. The reported bit rates are unequal. Verify the stored tensor scope in [the scalar audit](scalar.md).

| Instruct model | GPTQ 2.25 | GSQ 2.13 | QTIP 2.00 | Full | GSQ − QTIP from cells |
|---|---:|---:|---:|---:|---:|
| Llama 3.1 8B | 37.53 | 68.55 | 69.88 | 73.71 | −1.33 |
| Llama 3.1 70B | 57.38 | 75.57 | 77.25 | 78.99 | −1.69 |

QTIP is ahead of GSQ on every displayed 70B task. The reported 18.19-point lead of GSQ over GPTQ still leaves a 1.69-point deficit to a different representation. Distinguish the valuable claim “better optimization of a fixed scalar decoder” from an unrestricted compression-frontier claim. For the first, reproduce a tuned SignRoundV2 or GSQ-class optimizer and keep its representation. For the second, compare to QTIP, YAQA and newer trellis/codebook methods on **matched measured bytes**, using the same checkpoints, scope and scorer. See [the structured-quantization review](vector.md).

### A closer scalar competitor changes the target

[ReCast Tables 1–2](https://arxiv.org/pdf/2612.19368#page=7) report the following on Llama-3.1-Instruct with G128. The 2.125 and 2.25 rows have different scale/offset budgets. The first table omits model-wide scale refinement. The second includes it.

| Method | bpw | 8B before | 8B after | 70B before | 70B after |
|---|---:|---:|---:|---:|---:|
| SignRoundV2 | 2.125 | 65.30 | 67.80 | 75.45 | 76.72 |
| ReCast + GPTQ | 2.125 | 66.08 | 67.93 | 75.60 | 77.14 |
| ReCast + SignRoundV2 | 2.125 | 66.21 | 67.58 | 75.53 | 76.82 |
| ReCast + GPTQ asymmetric | 2.25 | 67.07 | 68.77 | 76.98 | 77.63 |
| ReCast + GPTQ ternary | 1.71 | 59.93 | 63.12 | 72.66 | 75.52 |

On the symmetric 70B grid, repeating the plain SignRoundV2 comparison would start only 0.15 points below ReCast + GPTQ. End-to-end scales add 1.54 points to ReCast + GPTQ. Run the new optimizer both before and after exactly the same refinement, on each side. The template, calibration and tensor policy also matter. ReCast reports 73.97 FP16 at 8B versus 73.71 in GSQ. Its §4.1.1 identifies an extra full-precision down projection in the GSQ 8B recipe. Do not equate external baselines across papers by checkpoint name alone. The 70B three-bit refined number of 79.17 already exceeds its own FP16 mean of 78.99. Treat 3-bit as a saturation check on this panel.

## A subtle weighting choice on reasoning benchmarks

[RTAQ Table 1](https://arxiv.org/pdf/2611.37751#page=8) has six numeric task columns for five tasks. The mean of the two GPQA scorers enters once. This reproduces all 18 reported means to their printed precision. Counting both separately double-weights that task.

| RTAQ checkpoint | Published five-task mean | Strict GPQA only | Flexible only | Naive six-column mean | Best other quantized row, published rule |
|---|---:|---:|---:|---:|---:|
| Qwen3.6-35B-A3B | 85.81 | 85.74 | 85.88 | 84.67 | MC-MoE 83.07 |
| Nemotron-3-Nano-30B-A3B | 77.68 | 77.70 | 77.66 | 75.92 | MC-MoE 76.30 |
| Next-80B-A3B-Thinking | 81.03 | 81.20 | 80.86 | 79.42 | TileQ 78.79 |

The 81.2 in §4.2 is consistent with strict-only scoring, which is one possible explanation. Preserve the table value when citing the table. On Nemotron, the 6.47-point advantage over GSQ drops to **0.80** when GPQA is removed. The advantage over MC-MoE falls from 1.38 to 0.90 under the same omission. For the 80B Thinking model, 8.2 of the summed 9.6 points of shortfall against BF16 come from GPQA and LiveCodeBench. Include coding and science in development using distinct examples. An AIME-only screen will miss much of that remaining gap. The compared methods differ in routed-expert bpw. The earlier 80B Instruct model is a different checkpoint.

## Reproducing the arithmetic

Run `python -B ptq/research_notes/method_search/panels.py` from the workspace root. No packages or downloads are required. Positive values in the difference fields favor the named candidate. The strongest-gain deletion uses the task with the largest candidate-minus-reference difference. The signed top-three fraction chooses the three largest differences in the direction of the net change and divides their sum by the signed total. It can exceed 100% if other tasks move in reverse. Columns explicitly labeled “equal columns” use all printed columns and are diagnostic for RTAQ. Round-off compatibility allows half a unit of each displayed cell's last digit plus the final mean's rounding.

For actual models preserve every per-item score and choice of extraction. Rerun with fresh calibration draws, compute paired intervals across prompts within each task, and recalculate the aggregate inside each resample. Cluster repeated attempts on the same prompt. Report the task vector, leave-one-task-out sensitivity, search budget and model rebuild variability alongside the main number. Do not post-select the weighting or the task list.
