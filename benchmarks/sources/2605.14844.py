# XFP: Quality-Targeted Adaptive Codebook Quantization with Sparse Outlier Separation for LLM Inference
hw = "RTX PRO 6000 Blackwell"
throughput = dict(benchmark="Single-stream decode",metric="Throughput",unit="tok/s",protocol="1,500 output tokens")
strict = dict(benchmark="GSM8K",metric="strict-match accuracy",shots="5",unit="%",evaluator="lm-eval-harness 0.4.11",
              protocol="1,319 problems, three seeds, mean ± SD")
table(8,"Table 4",[throughput,strict],[
    (dict(model="Qwen3.5-122B-A10B",hardware=hw+" TP=2",effective_bits="∼3.97"), "138 94.49±0.57"),
    (dict(model="Qwen3.5-122B-A10B",hardware=hw+" TP=1",effective_bits="∼3.97"), "110 94.62±0.67"),
    (dict(model="Qwen3.5-35B-A3B",hardware=hw+" TP=1",effective_bits="∼4.0"), "37 77.18±0.72"),
],method="XFP V2 auto",direction="higher")
table(9,"Table 6",[dict(split=x,benchmark="Decode",metric="Throughput",unit="tok/s") for x in ["long","medium","short"]] +
    [dict(benchmark="Math",metric="accuracy",unit="%")],[
    (dict(method="XFP auto"), "29.9 34.8 2.6 98"),
    (dict(method="Marlin INT4"), "25.8 29.6 2.5 94"),
],model="Qwen3.5-122B-A10B", hardware="DGX Spark SM121",protocol="bench.py, 50 problems",direction="higher")
table(9,"Table 7",[throughput,dict(strict,metric="flexible extraction accuracy"),strict],[
    (dict(method="XFP V2 auto",hardware=hw+" TP=1",effective_bits="∼3.97"),"110 94.54±0.67 94.62±0.67"),
    (dict(method="XFP V2 auto",hardware=hw+" TP=2",effective_bits="∼3.97"),"138 94.41±0.57 94.49±0.57"),
    (dict(method="Marlin INT4 (AutoRound)",hardware=hw+" TP=1",effective_bits="4.0"),"73.6 95.17±0.09 95.27±0.12"),
], model="Qwen3.5-122B-A10B", direction="higher")
table(10,"Table 8",[dict(method="XFP V2a",benchmark="Decode",metric="Throughput",unit="tok/s"),
        dict(method="XFP V2a",benchmark="Math",metric="accuracy",unit="%"),
        dict(method="Marlin INT4",benchmark="Decode",metric="Throughput",unit="tok/s")],[
    (dict(model="Qwen3.5-35B-A3B"), "204.0 90 -"),
    (dict(model="Qwen3.5-122B-A10B"), "108.1 96 73.6"),
    (dict(model="GLM-4.7-Flash"), "118.1 68 121.1"),
],hardware=hw+" TP=1",protocol="bench.py, 50 problems",direction="higher")
table(12,"Table 11",[dict(benchmark="Steady state",metric="VRAM per GPU",unit="GiB",direction="lower"),
    dict(benchmark="GSM8K",metric="strict accuracy",unit="%"),dict(benchmark="Long decode",metric="Throughput",unit="tok/s")],[
    (dict(method="INT4 + RIY",protocol="−36% pruning, n=50"), "∼75 33 ∼50"),
    (dict(method="INT4 + RIY",protocol="−24% pruning, n=50"), "∼80 44 ∼50"),
    (dict(method="XFP H1",protocol="0% pruning, n=50"), "72 52 65"),
    (dict(method="XFP H1.5",protocol="0% pruning, n=1319, single seed"), "83 66.72 100.9"),
],model="Qwen3.5-397B-A17B",hardware="2×RTX PRO 6000 TP=2",direction="higher")
coverage("Deployment comparisons from Tables 4, 6–8 and 11. Repeated measurements retain their own table locators. Excludes design tables, layer diagnostics and remaining operating points.")
