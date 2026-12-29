# Joint scale fitting for 2-bit MoE quantization

**Proposed method.** After quantizing the experts, refit their existing down-projection scales together. For tokens near a routing boundary, fit the two likely expert combinations in the same solve. Export only the new scales. Keep the integer codes, bit allocation, router, shared basis and scale precision fixed. The intended gain is higher task accuracy at exactly the same checkpoint size.

## What actually changes

Suppose two experts contribute errors of +0.2 and −0.2 after routing weights. Their sum is perfect on this token. An independent fit penalizes both errors. A joint fit can exploit the cancellation, but the next layer input or prompt might select a different partner. During calibration, include the second combination in proportion to how often this change happens after quantizing the preceding layers.

1. Record each token’s winning experts, runners-up and router scores. On a separate calibration draw, measure how often the last selected expert switches with the first excluded expert after upstream quantization, binned by their original logit gap. Track cases where several experts change. If the single swap explains little traffic, use the observed routes from the quantized prefix directly.
2. For each calibration token, use its original route and the route that exchanges those two experts. Recompute mixing weights on each route. Run both the low-bit and full-precision experts with identical inputs and the same forced route within each comparison. Subtract any unchanged shared-expert output. Let p be the estimated swap frequency. Minimize the sum of the two squared mixture errors weighted by 1−p and p, plus a penalty for moving scales away from their starting values.
3. In [BitsMoE, Eq. 22 and Appendix A](https://arxiv.org/pdf/2606.00079), down projections share an output basis. For one basis direction, each active expert supplies a scalar response multiplied by its routing weight. Fit the vector of magnitudes across experts with nonnegative ridge regression. For an orthonormal basis the directions separate exactly. For the decoded 8-bit basis, update the residual after each direction and repeat. Never activate omitted components.
4. Round the magnitudes back to their original storage dtype. Reload and verify tensor bytes and live-routing scores. At scale, stream directions in tiles, store only selected experts per token and time the solver. The [NumPy/SciPy implementation](refit.py) uses dense arrays for checking the math. It has no checkpoint reader or Intel kernels.

## A comparison that could justify a paper

Start with [Qwen3-30B-A3B-Base](https://huggingface.co/zjiayu064/Qwen3-30B-A3B-Base-BitsMoE-2bit) and confirm on [Qwen3-Next-80B-A3B-Instruct](https://huggingface.co/zjiayu064/Qwen3-Next-80B-A3B-Instruct-BitsMoE-2bit). The [BitsMoE paper, Table 1](https://arxiv.org/pdf/2606.00079#page=7) reports these seven-task means. Its precision label applies to expert compression. Measure total bytes including unquantized tensors.

| Model | 2-bit BitsMoE | FP16 | Proposed target if baseline reproduces |
|---|---:|---:|---:|
| 30B | 64.29 | 71.61 | 65.29 |
| 80B | 70.70 | 73.42 | 71.70 |

Use ARC-Easy, HellaSwag, MathQA, MMLU, OpenBookQA, WinoGrande at zero shots and GSM8K at five shots. Match the paper’s harness version 0.4.9.1 and the Instruct chat template. Pin each task’s scorer. Verify local baselines first. [The released runtime](https://github.com/ntuliuteam/BitsMoE) targets CUDA. First check one decoded layer on Intel before committing the full allocation. Expanded weights are adequate for a numerical check only.

**First batch.** On four spaced 30B layers and two calibration draws, compare unchanged weights, one scalar per expert, independently fitted component scales, ordinary joint fitting, joint fitting with a constant swap probability, and the margin-conditioned version. Give controls the same tuning budget, including access to both routes. Measure actual mixture error on disjoint text with real upstream quantization. If fitting extra routes fails to beat the strongest simple control on fresh data, drop that step. A local win earns one assembled checkpoint test on development tasks.

**Paper criterion.** Aim for +1 absolute mean accuracy point over the rescored baseline, an improvement over the strongest matched control and a positive paired 95% interval on untouched evaluation questions. Rebuild with fresh calibration draws and report variation. Compare newer competitive quantizers at the same total bytes before claiming a lead. Give Claude the calibration and development loop, keeping the final scorer and held-out examples separate.

[JointQ](https://arxiv.org/abs/2611.20384) and [JARQ](https://arxiv.org/abs/2609.38599) already jointly optimize group scales within matrices. [RTAQ](https://arxiv.org/pdf/2611.37751#page=7) already fits a gain per expert. [Recent allocation work](https://arxiv.org/abs/2612.20436) refines bit assignments jointly. The potential contribution here is the fit across co-selected experts with explicit exposure to alternative routes. Priority and real-model gains remain unverified.

## What has been tested

Run both scripts from the workspace root with Python, NumPy and SciPy.

```powershell
python -B ptq/research_opportunities/mixture_refit/refit.py
python -B ptq/research_opportunities/mixture_refit/swaps.py
```

The first script checks the solver against a direct joint solve, verifies route weighting and reproduces a case where changing partners breaks cancellation.

The [second script](swaps.py) tests a different idea from the blind proposals. It ranks equal-size precision assignments before or after refitting and gives every winner the same final joint fit. In 64 synthetic trials, ranking after a joint fit changed only 3 choices versus independent refitting and slightly worsened mean held-out squared error, 2.8898 versus 2.8791. Ranking with original scales scored 2.8664. This gives little reason to prioritize that allocation search. The toy uses four experts and one output direction. It cannot establish a result for the two-route algorithm or a real model.
