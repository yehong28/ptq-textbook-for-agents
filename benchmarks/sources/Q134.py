# ResQ: Mixed-Precision Quantization of Large Language Models with Low-Rank Residuals
def scheme(method, width):
    w, a, kv = width.split("/")
    mix = "1/8 channels in 8-bit, rest 4-bit" if w == "4.5" else None
    return dict(method=method, weight_bits=w, activation_bits=a, kv_bits=kv, mixed_precision=mix)


ppl = dict(benchmark="Wikitext", metric="perplexity", direction="lower")
tasks = [ppl, dict(benchmark="ARC-c/e, BoolQ, HellaSwag, Openbook QA, PIQA, SIQA, WinoGrande",
                   shots="0", metric="average accuracy", direction="higher"),
         dict(benchmark="MMLU", shots="0", metric="average accuracy", direction="higher")]
table(6, "Table 1", [dict(model=m, **c) for m in ("Meta-Llama-3-8B", "Meta-Llama-3-70B") for c in tasks], [
    (scheme("16-bit baseline", "16/16/16"), "6.1 67.1 63.1 2.9 73.1 75.9"),
    (scheme("RTN", "4/4/4"), "218.9 39.3 23.6 452.7 45.5 23.2"),
    (scheme("GPTQ", "4/4/4"), "166.3 39.8 23.3 11.6e3 34.9 25.5"),
    (scheme("SmoothQuant+", "4/4/4"), "78.2 42.5 24.7 - - -"),
    (scheme("QUIK", "4.5/4.5/4.5"), "14.2 51.6 32.7 8.0 58.2 51.1"),
    (scheme("QuaRot", "4/4/4"), "7.8 62.1 53.2 5.7 67.6 65.3"),
    (scheme("SpinQuant", "4/4/4"), "7.4 63.8 56.2 6.2 65.7 59.4"),
    (scheme("ResQ", "4.5/4.5/4.5"), "7.1 63.9 57.2 4.1 71.1 73.9"),
])
table(6, "Table 1", [dict(model=m, **c) for m in ("Llama-3.2-1B", "Llama-3.2-3B") for c in tasks], [
    (scheme("16-bit baseline", "16/16/16"), "9.8 54.9 36.9 7.8 62.7 54.8"),
    (scheme("RTN", "4/4/4"), "329.1 38.1 23.8 268.8 38.7 25.7"),
    (scheme("GPTQ", "4/4/4"), "108.9 38.0 24.9 178.3 40.3 24.8"),
    (scheme("SmoothQuant+", "4/4/4"), "228.9 38.0 24.1 96.1 39.0 25.9"),
    (scheme("QUIK", "4.5/4.5/4.5"), "21.8 44.3 25.1 15.8 48.8 31.1"),
    (scheme("QuaRot", "4/4/4"), "14.3 49.0 25.5 10.1 56.1 42.0"),
    (scheme("SpinQuant", "4/4/4"), "13.6 48.8 25.6 9.2 57.9 44.2"),
    (scheme("ResQ", "4.5/4.5/4.5"), "12.4 50.1 29.4 8.8 59.0 49.8"),
])
table(6, "Table 1", [dict(model=m, **c) for m in ("Qwen2.5-3B", "Qwen2.5-72B") for c in tasks], [
    (scheme("16-bit baseline", "16/16/16"), "8.0 63.8 66.1 3.9 73.4 84.3"),
    (scheme("RTN", "4/4/4"), "39033.0 35.1 23.4 45412.7 34.3 24.0"),
    (scheme("GPTQ", "4/4/4"), "9977.8 35.1 23.2 37967.2 34.5 23.3"),
    (scheme("SmoothQuant+", "4/4/4"), "73306.7 34.8 23.9 - - -"),
    (scheme("QUIK", "4.5/4.5/4.5"), "15.5 51.2 39.4 8.3 61.9 69.3"),
    (scheme("QuaRot", "4/4/4"), "68.8 47.7 28.9 4.9 70.3 80.1"),
    (scheme("ResQ", "4.5/4.5/4.5"), "9.0 61.1 61.2 4.6 72.0 81.5"),
])
generative = [dict(benchmark="GSM8K", metric=m, shots="5") for m in ["flexible extract", "strict match"]]
generative += [dict(benchmark="LongBench / " + b, metric="score") for b in ["qmsum", "samsum", "repobench-p"]]
table(6, "Table 2", generative, [
    (scheme("16-bit baseline", "16/16/16"), "51.0 50.6 23.9 44.8 66.4"),
    (scheme("QUIK", "4.5/4.5/4.5"), "2.3 0.0 10.5 25.2 37.6"),
    (scheme("QuaRot", "4/4/4"), "27.6 27.1 22.0 43.8 60.6"),
    (scheme("SpinQuant", "4/4/4"), "29.8 29.6 23.0 43.9 62.6"),
    (scheme("ResQ", "4.5/4.5/4.5"), "33.6 33.2 23.1 44.1 62.3"),
], model="Meta-Llama-3-8B", direction="higher")
table(6, "Table 2", generative, [
    (scheme("16-bit baseline", "16/16/16"), "25.1 24.9 23.1 43.0 64.4"),
    (scheme("QUIK", "4.5/4.5/4.5"), "2.5 0.0 15.9 31.7 30.9"),
    (scheme("QuaRot", "4/4/4"), "10.1 9.1 20.6 39.5 56.8"),
    (scheme("SpinQuant", "4/4/4"), "11.6 11.4 21.7 41.9 59.1"),
    (scheme("ResQ", "4.5/4.5/4.5"), "17.1 16.7 21.7 43.0 61.5"),
], model="Llama-3.2-3B", direction="higher")
table(7, "Table 3", [dict(model="Qwen2-VL-" + n + "-Instruct") for n in ("2B", "7B")], [
    (scheme("Baseline", "16/16/16"), "39.6 51.6"),
    (scheme("RTN", "4/4/4"), "25.0 26.7"),
    (scheme("GPTQ", "4/4/4"), "27.7 24.9"),
    (scheme("QuaRot", "4/4/4"), "24.0 24.5"),
    (scheme("QUIK", "4.5/4.5/4.5"), "26.3 28.9"),
    (scheme("ResQ", "4.5/4.5/4.5"), "29.7 47.0"),
    (scheme("RTN", "4/8/4"), "24.9 25.2"),
    (scheme("GPTQ", "4/8/4"), "23.4 24.3"),
    (scheme("QuaRot", "4/8/4"), "26.5 24.5"),
    (scheme("QUIK", "4.5/8/4.5"), "28.4 26.4"),
    (scheme("ResQ", "4.5/8/4.5"), "34.0 48.8"),
], benchmark="MMMU", metric="accuracy", protocol="Language model only, vision encoder stays at 16-bit", direction="higher")
table(7, "Table 4", [dict(model=m) for m in ("Meta-Llama-3-8B", "Llama-3.2-3B")], [
    (scheme("outlier+rot", "4.5/4.5/4.5"), "7.2 9.0"),
    (scheme("ResQ", "4.5/4.5/4.5"), "7.1 8.8"),
    (scheme("outlier+rot", "4.5/8/4.5"), "6.6 8.3"),
    (scheme("ResQ", "4.5/8/4.5"), "6.5 8.2"),
    (scheme("outlier+rot", "3.6/8/3.6"), "7.7 9.9"),
    (scheme("ResQ", "3.6/8/3.6"), "7.5 9.8"),
    (scheme("outlier+rot", "2.75/8/8"), "12.6 16.0"),
    (scheme("ResQ", "2.75/8/8"), "12.1 15.7"),
    (scheme("outlier+rot", "3.6/3.6/3.6"), "14.7 18.7"),
    (scheme("ResQ", "3.6/3.6/3.6"), "14.6 17.5"),
], **ppl)
table(8, "Table 5", tasks, [
    (dict(model="Qwen2.5-3B", method="QuaRot"), "68.8 47.7 28.9"),
    (dict(model="Qwen2.5-3B", method="SpinQuant"), "70.6 48.6 32.8"),
    (dict(model="Qwen2.5-3B", method="ResQ", mixed_precision="1/8 at 6-bit, 1/8 at 2-bit, rest at 4-bit"), "9.8 59.1 52.2"),
    (dict(model="Qwen2.5-7B", method="QuaRot"), "4e3 38.4 24.1"),
    (dict(model="Qwen2.5-7B", method="SpinQuant"), "3e3 38.6 24.3"),
    (dict(model="Qwen2.5-7B", method="ResQ", mixed_precision="1/8 at 6-bit, 1/8 at 2-bit, rest at 4-bit"), "34.2 56.2 58.0"),
    (dict(model="Qwen2.5-14B", method="QuaRot"), "6.8 67.1 70.9"),
    (dict(model="Qwen2.5-14B", method="SpinQuant"), "6.6 67.4 70.1"),
    (dict(model="Qwen2.5-14B", method="ResQ", mixed_precision="1/8 at 6-bit, 1/8 at 2-bit, rest at 4-bit"), "6.5 67.5 71.3"),
    (dict(model="Qwen2.5-32B", method="QuaRot"), "6.1 67.8 77.0"),
    (dict(model="Qwen2.5-32B", method="SpinQuant"), "6.0 67.9 77.6"),
    (dict(model="Qwen2.5-32B", method="ResQ", mixed_precision="1/8 at 6-bit, 1/8 at 2-bit, rest at 4-bit"), "5.9 69.1 77.9"),
    (dict(model="Qwen2.5-72B", method="QuaRot"), "4.9 70.3 80.1"),
    (dict(model="Qwen2.5-72B", method="ResQ", mixed_precision="1/8 at 6-bit, 1/8 at 2-bit, rest at 4-bit"), "4.9 71.1 80.1"),
], weight_bits="4", activation_bits="4", kv_bits="4")
table(8, "Table 6", [dict(method=m) for m in ["ResQ", "ResQ without UD", "ResQ without UA", "ResQ without UB", "ResQ without UC", "ResQ without UC and UB"]], [
    (dict(model="Llama-2-7b-hf"), "5.8 1550 2500 5.8 5.9 5.9"),
    (dict(model="Meta-Llama-3-8B"), "7.1 1607 37.4 7.2 7.3 7.4"),
    (dict(model="Llama-3.2-3B"), "8.8 279.2 39.0 9.0 9.2 9.4"),
], **ppl)
memory = [dict(method="FP16", format="FP16")]
for method in ["QuaRot", "ResQ"]:
    memory += [dict(method=method), dict(method=method, metric="compression vs FP16", direction="higher", unit="×")]
table(9, "Table 7", memory, [
    (dict(model="Meta-Llama-3-8B", protocol="Sequence length 8192"), "21.9 11.4 1.92 11.9 1.84"),
    (dict(model="Meta-Llama-3-8B", protocol="Sequence length 2048"), "16.7 6.8 2.45 7.2 2.31"),
    (dict(model="Meta-Llama-3-8B", protocol="Sequence length 512"), "15.4 5.6 2.75 6.1 2.54"),
    (dict(model="Llama-2-7B-hf", protocol="Sequence length 8192"), "18.1 6.2 2.91 6.8 2.66"),
    (dict(model="Llama-2-7B-hf", protocol="Sequence length 2048"), "13.9 4.2 3.30 4.7 2.95"),
    (dict(model="Llama-2-7B-hf", protocol="Sequence length 512"), "12.9 3.7 3.48 4.2 3.08"),
    (dict(model="Qwen2.5-14B", protocol="Sequence length 8192"), "OOM 19.5 - 21.3 -"),
    (dict(model="Qwen2.5-14B", protocol="Sequence length 2048"), "OOM 14.0 - 14.9 -"),
    (dict(model="Qwen2.5-14B", protocol="Sequence length 512"), "OOM 12.6 - 13.5 -"),
], benchmark="End-to-end inference", metric="memory usage", direction="lower", unit="GB", hardware="NVIDIA RTX 3090")
table(9, "Table 8", [
    dict(method="FP16", format="FP16", notes="Model parallelism"),
    dict(method="ResQ", notes="Data parallelism"),
    dict(method="ResQ vs FP16", metric="improvement over FP16", direction="higher", unit="×"),
], [
    (dict(protocol="Batch size 3, sequence length 10240"), "20783 4242 4.90"),
    (dict(protocol="Batch size 3, sequence length 8192"), "16373 3361 4.87"),
    (dict(protocol="Batch size 3, sequence length 4096"), "7871 1609 4.89"),
    (dict(protocol="Batch size 3, sequence length 2048"), "3888 806 4.82"),
    (dict(protocol="Batch size 6, sequence length 2048"), "7733 1560 4.96"),
    (dict(protocol="Batch size 9, sequence length 2048"), "11493 2309 4.98"),
], benchmark="End-to-end prefill", metric="time to first token", model="Meta-Llama-3-70B", direction="lower", unit="ms", hardware="3 NVIDIA A100 GPUs")
coverage("Main-body Tables 1–8. Preserves reported W/A/KV rates and mixed-precision channel assignments. Table 7 omits compression ratios where FP16 runs out of memory. Excludes plots and appendices.")
