# TernRefine: Gradient-Guided Fixed-Capacity Refinement of Ternary LLMs
pair = [dict(benchmark=b) for b in ("WikiText-2","C4")]
models = ["OPT-350M", "Llama-2-7B", "Qwen3-8B"]
table(8, "Table 1", pair, [
    (dict(model=models[0], method="FP16/BF16"), "3.0913 3.1175"),
    (dict(model=models[0], method="Affine baseline"), "4.3813 3.7676"),
    (dict(model=models[0], method="Affine matched random"), "4.3810 3.7682"),
    (dict(model=models[0], method="Affine + TernRefine-Fixed"), "4.3099 3.6736"),
    (dict(model=models[1], method="FP16/BF16"), "1.6998 1.9833"),
    (dict(model=models[1], method="Affine baseline"), "7.6208 7.5668"),
    (dict(model=models[1], method="Affine matched random"), "7.6215 7.5633"),
    (dict(model=models[1], method="Affine + TernRefine-Fixed"), "7.5501 7.4018"),
    (dict(model=models[2], method="FP16/BF16"), "2.2747 2.7363"),
    (dict(model=models[2], method="Affine baseline"), "4.5841 4.6619"),
    (dict(model=models[2], method="Affine matched random"), "4.5846 4.6583"),
    (dict(model=models[2], method="Affine + TernRefine-Fixed"), "4.5169 4.5655"),
], metric="NLL", direction="lower")
table(8, "Table 1", pair, [
    (dict(model=models[0], method="PT²"), "– –"),
    (dict(model=models[0], method="PT² + TernRefine-APG"), "– –"),
    (dict(model=models[1], method="PT²"), "11.6430 24.3244"),
    (dict(model=models[1], method="PT² + TernRefine-APG"), "10.7769±0.1386 21.7451±0.8101"),
    (dict(model=models[2], method="PT²"), "49.204 175.976"),
    (dict(model=models[2], method="PT² + TernRefine-APG"), "32.844±0.426 107.441±1.916"),
], metric="perplexity", direction="lower", notes="TernRefine reports mean ± sample standard deviation over fits 0/17/33.")
table(8, "Table 1", pair, [
    (dict(model=models[1]), "10.25 9.32"),
    (dict(model=models[2]), "24.93 20.27"),
], method="PT² + TernRefine-APG", metric="NLL gap recovered", unit="%", direction="higher")
delta = [dict(benchmark="Validation")] + pair
settings = dict(metric="ΔNLL", direction="lower", notes="Mean ± sample standard deviation.")
table(8, "Table 2", delta + [dict(benchmark="Val/W2/C4", metric="wins", direction="higher")], [
    (dict(model=models[0], method="QGP"), "−0.0631±0.0625 −0.0627±0.0337 −0.0653±0.0452 4/5/4"),
    (dict(model=models[0], method="FP-point task grad."), "+0.1201±0.0630 +0.1075±0.0669 +0.1082±0.0663 0/0/1"),
    (dict(model=models[0], method="Reconstruction"), "−0.0025±0.0021 −0.0010±0.0008 −0.0020±0.0016 5/5/5"),
    (dict(model=models[0], method="Random"), "−0.0034±0.0025 −0.0030±0.0018 −0.0027±0.0019 5/5/5"),
    (dict(model=models[1], method="QGP"), "−0.0560±0.0215 −0.0682±0.0505 −0.0043±0.0625 3/3/1"),
    (dict(model=models[1], method="FP-point task grad."), "+0.0013±0.0058 +0.0060±0.0108 +0.0110±0.0112 2/1/1"),
], **settings)
table(9, "Table 3", delta, [
    (dict(method="Fixed K=16"), "−0.3060±0.0151 −0.4134±0.0111 −0.1660±0.0165"),
    (dict(method="Fixed K=32"), "−0.3025±0.0378 −0.4355±0.0170 −0.1411±0.0381"),
    (dict(method="Fixed K=64"), "−0.2389±0.0782 −0.4230±0.0424 −0.0461±0.0763"),
    (dict(method="APG"), "−0.3150±0.0281 −0.4252±0.0170 −0.1671±0.0176"),
], model=models[0], **settings)
table(9, "Table 4", [dict(benchmark=b) for b in "HellaSwag PIQA ARC-Easy ARC-Challenge WinoGrande MMLU Macro".split()], [
    (dict(model=models[1], method="FP"), "75.99 79.27 74.62 46.33 69.06 40.78 64.34"),
    (dict(model=models[1], method="PT²"), "41.54 62.68 42.09 23.89 58.72 23.02 41.99"),
    (dict(model=models[1], method="PT² + TernRefine"), "44.81±0.58 64.40±0.77 44.36±0.04 25.82±0.21 57.09±0.78 23.30±0.20 43.30±0.36"),
    (dict(model=models[2], method="FP"), "74.94 77.69 80.68 56.74 68.11 72.95 71.85"),
    (dict(model=models[2], method="PT²"), "30.32 56.20 33.46 23.38 51.78 22.90 36.34"),
    (dict(model=models[2], method="PT² + TernRefine"), "32.19±0.42 56.57±0.60 37.46±0.46 24.91±0.48 52.33±1.11 22.95±0.05 37.74±0.24"),
], evaluator="lm-evaluation-harness", shots="0", metric="accuracy", direction="higher", notes="TernRefine reports mean ± standard deviation over three fitted endpoints.")
coverage("Main Tables 1–4. NLL and perplexity retained separately. Figures and appendix omitted.")
