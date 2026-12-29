# KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference
llama = "Llama-3.1-8B-Instruct"
qwen = "Qwen2.5-7B-Instruct"
pairs = [dict(kv_bits=k) for k in "KV8 K8V4 K8V2 K4V8 KV4 K4V2 K2V8 K2V4 KV2".split()]
table(4, "Table 2", pairs, [
    (dict(model="Llama3-8B-Instruct"), "9.95 9.94 10.04 9.99 9.99 10.11 31.92 31.48 37.29"),
    (dict(model="Llama2-7B-chat-hf"), "11.60 11.60 11.67 11.61 11.62 11.67 13.86 13.92 14.92"),
    (dict(model="Llama2-13B-chat-hf"), "10.04 10.05 10.08 10.06 10.07 10.11 13.30 13.37 14.25"),
    (dict(model="Mistral-7B-Instruct-v0.3"), "8.28 8.27 8.35 8.31 8.29 8.44 12.61 12.71 15.18"),
    (dict(model="Qwen2.5-3B-Instruct"), "10.60 10.59 11.36 11.11 11.11 12.28 147.03 151.30 251.89"),
    (dict(model="Qwen2.5-7B-Instruct"), "9.56 9.39 9.45 220.83 235.03 149.15 1866.33 1831.33 4016.10"),
    (dict(model="Qwen2.5-Math-7B-Instruct"), "168.92 169.60 175.34 588.34 599.02 725.10 1746.07 1760.31 1829.26"),
    (dict(model="Qwen2.5-14B-Instruct"), "6.65 6.67 7.19 6.81 6.83 7.32 16.05 16.37 18.22"),
    (dict(model="Qwen2.5-32B-Instruct"), "6.68 6.85 6.34 6.47 6.52 6.43 9.13 9.20 9.56"),
], benchmark="wikitext",metric="word perplexity",direction="lower",method="KIVI-HQQ",evaluator="lm-eval-harness")
table(5, "Table 3", pairs, [(dict(model=llama),"0.014 0.100 0.401 0.168 0.207 0.453 0.882 0.892 0.962")],
      benchmark="GSM8K",protocol="First 20 prompts",metric="relative attention output error",
      method="Per-token-asym",direction="lower")

def setup(mode,precision):
    row = dict(method=precision,format=mode)
    if precision.startswith("KVTuner-C"):
        row.update(effective_bits=precision.split("-C")[1], mixed_precision="Layer-wise KV")
    elif precision.startswith("KIVI-"):
        row["kv_bits"]=precision[-1]
    elif precision=="BF16":
        row.update(kv_bits="16")
    else:
        row["kv_bits"]=precision
    return row
gsm = [dict(shots=s,prompt=p) for p in ["Few-shot CoT","Few-shot as multiturn"] for s in ["4","8","16"]]
gsm.append(dict(metric="average accuracy"))
table(8, "Table 5", gsm, [
    (dict(model="Llama-3.1-8B-Instruct", **setup("BF16","BF16")), "0.7635 0.7741 0.7854 0.8355 0.8309 0.8332 0.8038"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("Per-token-asym","KV8")), "0.7635 0.7710 0.7908 0.8340 0.8302 0.8279 0.8029"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("Per-token-asym","KV4")), "0.7240 0.7506 0.7354 0.8211 0.8180 0.8097 0.7765"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("Per-token-asym","KV2")), "0.0174 0.019 0.0250 0.0167 0.019 0.0197 0.0195"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("Per-token-asym","KVTuner-C5.44")), "0.7604 0.7726 0.7726 0.8287 0.8385 0.8309 0.8006"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("Per-token-asym","KVTuner-C3.59")), "0.7210 0.7316 0.7407 0.8021 0.8014 0.7991 0.7660"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("KIVI","KIVI-8")), "0.7733 0.7748 0.7756 0.8347 0.8317 0.8294 0.8033"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("KIVI","KIVI-4")), "0.7566 0.7718 0.7839 0.8370 0.8241 0.8332 0.8011"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("KIVI","KIVI-2")), "0.6073 0.6080 0.5929 0.6649 0.6543 0.6687 0.6327"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("KIVI","KVTuner-C4.91")), "0.7506 0.7665 0.7657 0.8173 0.8188 0.8378 0.7928"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("KIVI","KVTuner-C3.25")), "0.7483 0.7566 0.7604 0.8362 0.8256 0.8279 0.7925"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("BF16","BF16")), "0.6020 0.6490 0.7020 0.5679 0.6005 0.6490 0.6284"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("Per-token-asym","KV8")), "0.5959 0.6573 0.7081 0.5686 0.6080 0.6323 0.6284"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("Per-token-asym","KV4")), "0.1888 0.1721 0.2312 0.2229 0.2616 0.2464 0.2205"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("Per-token-asym","KV2")), "0.0099 0.0121 0.0106 0.0106 0.0091 0.0129 0.0109"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("Per-token-asym","KVTuner-C5.06")), "0.6058 0.6664 0.6823 0.5914 0.6133 0.6490 0.6347"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("Per-token-asym","KVTuner-C4.00")), "0.6156 0.6482 0.6672 0.5815 0.6118 0.6422 0.6278"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("KIVI","KIVI-8")), "0.5974 0.6619 0.7096 0.5648 0.5989 0.6346 0.6279"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("KIVI","KIVI-4")), "0.6156 0.6550 0.7066 0.5732 0.6073 0.6414 0.6332"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("KIVI","KIVI-2")), "0.0546 0.0576 0.0675 0.047 0.0478 0.0591 0.0556"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("KIVI","KVTuner-C3.44")), "0.5989 0.6429 0.7089 0.5701 0.5997 0.6475 0.6280"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("KIVI","KVTuner-C3.17")), "0.6065 0.6444 0.6998 0.5512 0.5891 0.6406 0.6219"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("BF16","BF16")), "0.8059 0.8287 0.8218 0.7081 0.7339 0.7544 0.7755"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("Per-token-asym","KV8")), "0.7998 0.8203 0.8196 0.7134 0.7384 0.7354 0.7712"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("Per-token-asym","KV4")), "0.0106 0.0121 0.0121 0.003 0.003 0.0061 0.0078"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("Per-token-asym","KV2")), "0.0068 0.0099 0.0076 0.0083 0.0106 0.0106 0.0090"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("Per-token-asym","KVTuner-C5.00")), "0.7885 0.8302 0.8203 0.6914 0.7445 0.7468 0.7703"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("Per-token-asym","KVTuner-C4.00")), "0.7847 0.8112 0.7726 0.6929 0.7331 0.7407 0.7559"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("KIVI","KIVI-8")), "0.8021 0.8271 0.8302 0.7066 0.7354 0.7506 0.7753"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("KIVI","KIVI-4")), "0.0735 0.1137 0.1554 0.0667 0.0705 0.1463 0.1043"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("KIVI","KIVI-2")), "0.0379 0.0402 0.0356 0.0326 0.0258 0.0235 0.0326"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("KIVI","KVTuner-C5.96")), "0.8218 0.8309 0.8150 0.6907 0.7248 0.7513 0.7724"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("KIVI","KVTuner-C3.92")), "0.5959 0.6664 0.6558 0.5588 0.6156 0.6035 0.6160"),
], benchmark="GSM8K",metric="accuracy",direction="higher")
gpqa = [dict(shots=s) for s in ["5","10","20"]]+[dict(metric="average accuracy")]
table(8, "Table 6", gpqa, [
    (dict(model="Llama-3.1-8B-Instruct", **setup("BF16","BF16")), "0.3095 0.3114 0.2985 0.3065"),
    (dict(model="Mistral-7B-Instruct-v0.3", **setup("BF16","BF16")), "0.2930 0.2784 0.2766 0.2827"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("Per-token-asym","KV8")), "0.3242 0.3022 0.3059 0.3108"),
    (dict(model="Mistral-7B-Instruct-v0.3", **setup("Per-token-asym","KV8")), "0.2985 0.2839 0.2784 0.2869"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("Per-token-asym","KV4")), "0.3095 0.3168 0.3077 0.3113"),
    (dict(model="Mistral-7B-Instruct-v0.3", **setup("Per-token-asym","KV4")), "0.3040 0.2839 0.3022 0.2967"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("Per-token-asym","KV2")), "0.1996 0.2198 0.2473 0.2222"),
    (dict(model="Mistral-7B-Instruct-v0.3", **setup("Per-token-asym","KV2")), "0.2857 0.2106 0.2344 0.2436"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("Per-token-asym","KVTuner-C5.43")), "0.3187 0.3077 0.3187 0.3150"),
    (dict(model="Mistral-7B-Instruct-v0.3", **setup("Per-token-asym","KVTuner-C5.38")), "0.3004 0.2839 0.2912 0.2918"),
    (dict(model="Llama-3.1-8B-Instruct", **setup("Per-token-asym","KVTuner-C3.59")), "0.3223 0.3205 0.3059 0.3162"),
    (dict(model="Mistral-7B-Instruct-v0.3", **setup("Per-token-asym","KVTuner-C3.78")), "0.3260 0.2857 0.3040 0.3052"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("BF16","BF16")), "0.3059 0.3095 0.3150 0.3101"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("BF16","BF16")), "0.3168 0.3352 0.3297 0.3272"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("Per-token-asym","KV8")), "0.3095 0.3059 0.3187 0.3114"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("Per-token-asym","KV8")), "0.3242 0.3333 0.3407 0.3327"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("Per-token-asym","KV4")), "0.2564 0.2711 0.2692 0.2656"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("Per-token-asym","KV4")), "0.0586 0.0641 0.0751 0.0659"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("Per-token-asym","KV2")), "0.0971 0.0806 0.1026 0.0934"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("Per-token-asym","KV2")), "0.2216 0.1941 0.1996 0.2051"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("Per-token-asym","KVTuner-C5.06")), "0.2985 0.3040 0.3278 0.3101"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("Per-token-asym","KVTuner-C5.0")), "0.3315 0.3297 0.3187 0.3266"),
    (dict(model="Qwen2.5-3B-Instruct", **setup("Per-token-asym","KVTuner-C3.64")), "0.2949 0.3059 0.2985 0.2998"),
    (dict(model="Qwen2.5-7B-Instruct", **setup("Per-token-asym","KVTuner-C4.0")), "0.3333 0.3223 0.3205 0.3254"),
], benchmark="GPQA Extended",metric="accuracy",direction="higher")
table(9, "Table 7", [setup("KIVI",p) for p in "BF16 KV8 K8V4 KV4 KVTuner-C5.96 KVTuner-C3.92".split()], [
    (dict(model=qwen), "0.7956 0.7992 0.8001 0.7723 0.7956 0.7903"),
], benchmark="LongBench 20 tasks",metric="accuracy",direction="higher")
table(9, "Table 7", [setup("Per-token-asym",p) for p in "BF16 KV8 K8V4 KV4 KVTuner-C5.0 KVTuner-C4.0".split()], [
    (dict(model=qwen), "0.7956 0.7971 0.7953 0.6343 0.8005 0.7960"),
], benchmark="LongBench 20 tasks",metric="accuracy",direction="higher")

speed = dict(metric="throughput",unit="tokens/s")
gain = dict(metric="throughput gain over KV8",unit="%")
cols = [{**setup("KIVI",p), **speed} for p in ["KV8","K8V4","KV4","K4V2"]]
cols += [{**setup("KIVI",p), **metric} for p in ["KVTuner-C4.91","KVTuner-C3.25"] for metric in [speed,gain]]
table(9, "Table 8", cols, [
    (dict(protocol="Batch 64, input length 128"),"3836 4193 4567 4697 4240 +10.53 4652 +21.25"),
    (dict(protocol="Batch 16, input length 512"),"1102 1205 1275 1304 1239 +12.41 1296 +17.55"),
    (dict(protocol="Batch 8, input length 1024"),"549 597 632 645 600 +9.22 641 +16.79"),
], model=llama,benchmark="End-to-end generation",direction="higher")
coverage("Numeric Tables 2–3 and 5–8. Table 1 is a qualitative answer example and Table 4 lists retained precision pairs. Tables 5–7 preserve distinct quantization modes, prompts and printed averages. Figures and appendices excluded.")
