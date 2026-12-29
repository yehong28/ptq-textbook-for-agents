# Replay calibration weightings on fixed activations

[Runner](cached_fits.py) · [81 synthetic fits](cached_demo.csv) · [Tests](test_cached_fits.py) · [Research plan](../README.md)

**The best weighting depends on what the evaluation counts.** In the synthetic example below, assigning topic B to short windows and weighting windows equally raises balanced reconstruction loss by 6.57% and lowers loss by 2.06% under an illustrative deployment mix with 75% B. The evaluation changes while the fitted weights stay fixed.

## What the fixture shows

For each of three independent synthetic linear layers, the experiment draws three calibration streams, reuses the layer’s held-out vectors and fits nine quantizers per stream. Each layer has 128 inputs and 32 outputs. Each stream has 131,072 calibration vectors with half from each topic. The table shows mean percentage changes from equal token weighting across the nine layer and stream pairs. Lower loss is better.

| Short windows | Window mass | A error | B error | Equal topics | 25% A, 75% B |
|---|---|---:|---:|---:|---:|
| A only | √length | −4.10% | +10.12% | +3.04% | +6.58% |
| A only | Equal | −9.76% | +24.16% | +7.31% | +15.76% |
| Both equally | √length | −0.004% | −0.017% | −0.005% | −0.010% |
| Both equally | Equal | −0.19% | −0.32% | −0.25% | −0.28% |
| B only | √length | +9.92% | −6.03% | +1.91% | −2.07% |
| B only | Equal | +23.95% | −10.66% | +6.57% | −2.06% |

These nine pairs share weights and held-out data within layer. The experiment illustrates the design and checks its implementation. It cannot estimate how often a given effect occurs in language models. The [earlier control](controls.md) uses different topic proportions, sample sizes and grids.

## Run it

From the directory containing `ptq/`, with NumPy installed, use a fresh CSV path. The demo writes no model or activation files.

```powershell
python -B ptq/research_opportunities/pilot/cached_fits.py --demo --deployment-a 0.25 --out demo_replay.csv
python -B -m unittest discover -s ptq/research_opportunities/pilot
```

For real activations, replace the demo input with a directory of uncompressed NumPy arrays. Each layer directory has one weight matrix and two fixed validation sets. Each stream subdirectory contains both calibration topics. Layer and stream names are arbitrary. Use the same stream names across layers.

```text
cache/
  layer_03/
    weight.npy           [output rows, input width]
    heldout_a.npy        [validation positions A, input width]
    heldout_b.npy        [validation positions B, input width]
    draw_01/
      cal_a.npy          [calibration positions A, input width]
      cal_b.npy          [calibration positions B, input width]
    draw_02/ ...
  layer_11/ ...
```

```powershell
python -B ptq/research_opportunities/pilot/cached_fits.py --cache cache --short 512 --deployment-a 0.25 --out layer_replay.csv
```

- Save floating-point arrays from the input to each affine map. Use the weight orientation shown above. Each input width must be a multiple of 128. Remove padding and keep the same token order across layers. Save 65,536 positions per topic to match the example, or any equal positive counts divisible by eight times the short length.
- Split calibration from validation by source document before capture. Randomize block order within topic independently of the topic’s original document lengths. Retain the permutation and document identifiers separately. A numeric array cannot prove source independence.
- Record the checkpoint revision, tokenizer, attention implementation, masks, data split, original sequence lengths and stream seeds alongside the run. Set the deployment share in advance. For a new experiment, replicate across models and report paired differences per model.
- Inputs are memory-mapped and accumulated in 2,048-row batches. The NumPy reference solver still holds several dense input-width square matrices in float64 and performs a dense solve for each fit. Start with one narrow layer. Output row subsampling reduces solver output work while leaving the input-width solve unchanged.

## How the pairing works

Cut each flattened calibration topic into two equal halves. Assign two of the four halves to short windows of length 512 and the other two to windows of length 2,048. The mixed assignment uses the first half of each topic for short windows. There are 128 short and 32 long windows at the example budget. The windows define how to weight existing vectors. They do not change attention, token identity or position.

For window length L, each token has weight proportional to L⁻ᵅ. Use α equal to 0, ½ or 1 for token, square-root or document weighting. The last gives equal weight to every window, equivalent to equal document weighting only when each window represents one document. For A-only short windows, the three rules give topic A a total fitting mass of ½, ⅔ and ⅘. The implementation combines four precomputed second moments and normalizes the weights to sum to one.

Fit asymmetric three-bit GPTQ, groups of 32, blocks of 128, damping at 1% of the mean diagonal, no activation permutation. All grids use original weights. Validate topic loss as the sum of squared output errors divided by the dense output energy for that topic. Mix the two normalized losses before taking the paired percentage change. If a baseline loss is exactly zero, the percentage is left blank. Each code digest covers the unpacked integer matrix, excluding scales, offsets and serialization.

**Interpretation.** A sign change when A and B swap points to a topic-weighting effect on this cache. To test whether context length itself changes behavior, capture fresh short and long sequences within each topic. Match token budgets and inspect the actual attention backend. Repeating a fixed cache cannot answer that second question.
