# What Single-Prompt Accuracy Misses
note = "Prompt reliability audit. No quantizer or bit precision is specified."
table(4, "Table 1", [dict(prompt="Adjacent, three-variant mean"),dict(prompt="Reordered"),
    dict(metric="Accuracy drop", direction="lower",protocol="95% percentile-bootstrap interval")], [
    (dict(benchmark="AG News", model="Llama-3.2-3B"), ["0.747","0.276","0.471 [0.422, 0.519]"]),
    (dict(benchmark="AG News", model="Phi-4-mini"), ["0.818","0.474","0.344 [0.295, 0.389]"]),
    (dict(benchmark="AG News", model="Gemma-3-4B"), ["0.787","0.338","0.449 [0.395, 0.501]"]),
    (dict(benchmark="AG News", model="Mistral-7B"), ["0.739","0.416","0.323 [0.267, 0.375]"]),
    (dict(benchmark="AG News", model="Qwen-2.5-7B"), ["0.892","0.660","0.232 [0.192, 0.275]"]),
    (dict(benchmark="SST-2", model="Llama-3.2-3B"), ["0.842","0.620","0.222 [0.173, 0.271]"]),
    (dict(benchmark="SST-2", model="Phi-4-mini"), ["0.921","0.860","0.061 [0.034, 0.088]"]),
    (dict(benchmark="SST-2", model="Gemma-3-4B"), ["0.923","0.488","0.435 [0.387, 0.479]"]),
    (dict(benchmark="SST-2", model="Mistral-7B"), ["0.884","0.434","0.450 [0.405, 0.497]"]),
    (dict(benchmark="SST-2", model="Qwen-2.5-7B"), ["0.897","0.832","0.065 [0.041, 0.089]"]),
], metric="accuracy",method="Instruction reordering", direction="higher", notes=note+" n=500 per cell.")
table(5, "Table 2", [dict(metric="accuracy",direction="higher"),dict(metric="token-level ECE",direction="lower"),
                    dict(metric="verbalized ECE",direction="lower"),dict(metric="∆ECE")], [
    (dict(model="Gemma-3-4B"), "0.157 0.497 0.783 +0.286"),
    (dict(model="Qwen-2.5-7B"), "0.259 0.315 0.673 +0.358"),
    (dict(model="Phi-4-mini"), "0.294 0.192 0.608 +0.416"),
    (dict(model="Llama-3.2-3B"), "0.227 0.085 0.625 +0.540"),
    (dict(model="Mistral-7B"), "0.275 0.125 0.707 +0.582"),
], benchmark="MMLU-Pro", method="Confidence audit", protocol="Mean over variants with VPR ≥ 0.80",notes=note)
table(6, "Table 3", [dict(benchmark=x) for x in ["SST-2","MNLI","AG News","ARC-C","MMLU-Pro"]], [
    (dict(model="Llama-3.2-1B"), "0.202 0.110 0.414 0.098 0.036"),
    (dict(model="Gemma-3-1B"), "0.296 0.160 0.464 0.176 0.144"),
    (dict(model="SmolLM2-1.7B"), "0.398 0.008 0.456 0.056 0.110"),
    (dict(model="Qwen-2.5-3B"), "0.028 0.402 0.610 0.054 0.084"),
    (dict(model="Llama-3.2-3B"), "0.270 0.110 0.536 0.098 0.064"),
    (dict(model="Phi-4-mini"), "0.084 0.030 0.374 0.046 0.106"),
    (dict(model="Gemma-3-4B"), "0.456 0.254 0.494 0.370 0.156"),
    (dict(model="DeepSeek-R1-7B"), "0.916 0.538 0.754 0.568 0.260"),
    (dict(model="Mistral-7B"), "0.500 0.254 0.374 0.104 0.014"),
    (dict(model="Qwen-2.5-7B"), "0.096 0.218 0.236 0.048 0.188"),
], metric="Accuracy spread", method="Prompt perturbation", protocol="Max minus min across four non-format_change variants",notes=note)
table(8, "Table 4", [dict(method=m,metric=k,unit="%" if k=="Gap recovery" else None)
    for m,k in [("Non-fc mean","accuracy"),("First-char","accuracy"),("Regex","accuracy"),("Regex","Gap recovery"),
        ("Constrained","accuracy"),("Constrained","Gap recovery")]], [
    (dict(model="Llama-3.2-3B"), "0.751 0.098 0.712 94.0 0.732 97.1"),
    (dict(model="Phi-4-mini"), "0.842 0.180 0.848 100.9 0.862 103.0"),
    (dict(model="Gemma-3-4B"), "0.705 0.198 0.758 110.5 0.786 116.0"),
    (dict(model="Mistral-7B"), "0.783 0.128 0.748 94.7 0.766 97.4"),
    (dict(model="Qwen-2.5-7B"), "0.897 0.104 0.710 76.4 0.896 99.9"),
    (dict(model="Mean"), "0.796 0.142 0.755 93.8 0.808 102.0"),
], benchmark="ARC-Challenge", direction="higher", notes=note+" The mean row shows a ratio of means.")
coverage("All four main reliability tables for open-weight models. This study evaluates prompts and scoring, with no quantization comparison. Excludes figures and supplements.")
