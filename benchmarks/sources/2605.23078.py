# GEMQ
models = ["DeepSeekV2-Lite","Qwen1.5-MoE-A2.7B","Qwen3-30B-A3B","Mixtral-8×7B"]
ppl = [dict(benchmark=b,split="test",metric="perplexity",direction="lower") for b in ["WikiText2","C4"]]
tasks = ppl + [dict(benchmark="Seven tasks",shots="0",metric="average accuracy",direction="higher",unit="%")]
table(6,"Table 1",[dict(c,model=m) for m in models for c in tasks],[
    (dict(method="FP",effective_bits="16.0"), "6.31 9.32 64.24 7.22 10.01 62.32 8.71 14.06 71.57 3.84 7.40 70.97"),
    (dict(method="Uniform",effective_bits="2.5"), "8.14 13.59 59.81 10.36 20.67 44.12 10.29 17.45 65.58 6.10 10.35 65.49"),
    (dict(method="PMQ",effective_bits="2.5"), "6.95 10.74 59.60 9.01 13.57 54.57 10.94 17.01 61.96 5.10 9.21 64.34"),
    (dict(method="GEMQ",effective_bits="2.5"), "6.65 10.51 60.73 8.02 12.25 58.38 9.39 15.19 65.69 5.03 9.02 65.13"),
    (dict(method="Uniform",effective_bits="2.0"), "9.57 16.90 50.06 14.25 34.59 41.06 10.97 19.05 61.28 6.29 11.73 55.72"),
    (dict(method="PMQ",effective_bits="2.0"), "7.99 12.55 52.52 10.47 16.29 52.41 13.91 19.84 51.39 6.10 11.36 60.38"),
    (dict(method="GEMQ",effective_bits="2.0"), "7.27 11.93 53.80 8.79 14.44 54.87 10.34 16.77 60.53 6.03 10.89 59.98"),
    (dict(method="Uniform",effective_bits="1.5"), "15.37 32.04 45.07 50.73 169.65 35.96 21.09 47.80 49.42 10.67 25.39 47.45"),
    (dict(method="PMQ",effective_bits="1.5"), "11.05 18.31 46.91 14.10 23.88 47.58 20.85 34.59 42.08 8.47 20.77 51.78"),
    (dict(method="GEMQ",effective_bits="1.5"), "9.15 16.64 47.27 12.69 21.63 50.55 12.16 20.46 52.45 7.93 16.20 52.00"),
],notes="Bit values are averages per expert.")
table(6,"Table 2",ppl+[dict(metric="average accuracy",shots="0",direction="higher")],[
    (dict(method="SpQR",weight_bits="2.5",activation_bits="16",protocol="SpQR task set"), "5.40 9.35 64.92"),
    (dict(method="GEMQ",weight_bits="2.5",activation_bits="16",protocol="SpQR task set"), "5.03 9.02 65.13"),
    (dict(method="SpQR",weight_bits="1.5",activation_bits="16",protocol="SpQR task set"), "Inf Inf 31.87"),
    (dict(method="GEMQ",weight_bits="1.5",activation_bits="16",protocol="SpQR task set"), "7.93 16.20 52.00"),
    (dict(method="MoEQuant",weight_bits="3",activation_bits="16",protocol="MoEQuant task set"), "4.90 8.24 57.24"),
    (dict(method="GEMQ",weight_bits="3",activation_bits="16",protocol="MoEQuant task set"), "4.37 8.06 59.49"),
    (dict(method="EAQuant",weight_bits="3",activation_bits="4",protocol="EAQuant task set"), "5.27 8.23 71.23"),
    (dict(method="GEMQ",weight_bits="3",activation_bits="16",protocol="EAQuant task set"), "4.37 8.06 76.10"),
    (dict(method="GEMQ",weight_bits="2.5",activation_bits="16",protocol="EAQuant task set"), "5.03 9.02 72.52"),
],model=models[3],benchmark="Baseline-specific task set")
table(6,"Table 3",tasks+[dict(benchmark="GSM8K",metric="accuracy",direction="higher")],[
    (dict(method="FP"), "3.84 7.40 70.97 57.77"),
    (dict(method="PMQ",calibration="C4",effective_bits="2.5"), "5.10 9.21 64.34 33.06"),
    (dict(method="GEMQ",calibration="C4",effective_bits="2.5"), "5.03 9.02 65.13 31.77"),
    (dict(method="PMQ",calibration="MATH+C4",effective_bits="2.5"), "5.20 9.25 65.23 41.93"),
    (dict(method="GEMQ",calibration="MATH+C4",effective_bits="2.5"), "5.18 9.17 66.47 42.30"),
    (dict(method="PMQ",calibration="C4",effective_bits="2.0"), "6.10 11.36 60.38 19.48"),
    (dict(method="GEMQ",calibration="C4",effective_bits="2.0"), "6.03 10.89 59.98 12.89"),
    (dict(method="PMQ",calibration="MATH+C4",effective_bits="2.0"), "6.16 11.25 60.20 23.84"),
    (dict(method="GEMQ",calibration="MATH+C4",effective_bits="2.0"), "6.03 10.77 61.07 23.12"),
],model=models[3])
table(8,"Table 5",ppl,[
    (dict(method="FP"), "3.84 7.40"),
    (dict(method="w/o Calibration",effective_bits="1.5"), "9.66 23.53"),
    (dict(method="w/ FP Router Logits",effective_bits="1.5"), "9.29 22.72"),
    (dict(method="w/ Router Fine-Tuned",effective_bits="1.5"), "7.69 17.18"),
],model=models[3])
table(8,"Table 6",ppl+[dict(benchmark="Router",metric="Change ratio",unit="%")],[
    (dict(protocol="Importance estimator FP"), "9.66 23.53 41.31"),
    (dict(protocol="Importance estimator 4-bit"), "9.39 22.92 39.10"),
    (dict(protocol="Importance estimator 2-bit"), "9.33 22.80 34.69"),
    (dict(protocol="Importance estimator 2-bit (RFT)"), "9.01 21.88 38.38"),
],model=models[3],method="GEMQ",effective_bits="1.5")
table(9,"Table 7",[dict(model=m,metric=k,unit=u,direction=d) for m in [models[0],models[3]] for k,u,d in
    [("Maximum memory","GB","lower"),("Speed","tok/s","higher")]],[
    (dict(method="FP",effective_bits="16.0"), "31.6 159.4 OOM -"),
    (dict(method="GEMQ",effective_bits="2.5"), "7.2 229.8 17.8 82.5"),
    (dict(method="GEMQ",effective_bits="2.0"), "6.2 237.1 14.9 84.6"),
    (dict(method="GEMQ",effective_bits="1.5"), "5.2 248.4 12.0 88.6"),
],benchmark="Decoding",hardware="Single NVIDIA H100-80G",protocol="Batch 1")
coverage("Tables 1–3 and 5–7. Excludes resource breakdown, relative deltas and plots.")
