# LC-QAT (2026)
qa = [dict(benchmark=b,metric="accuracy",direction="higher",shots="0")
      for b in ["ARC-Challenge","ARC-Easy","BoolQ","HellaSwag","PIQA","WinoGrande","Average"]]
perf = qa + [dict(benchmark="Zero-shot QA",metric="Per.",direction="higher")]
cols = [dict(benchmark="WikiText-2",metric="perplexity",direction="lower",split="test")] + perf
table(7, "Table 1",cols,[
    (dict(method="FP16",model="QWEN-3-8B"), "9.72 56.40 80.89 86.64 74.96 77.48 68.35 74.12 1.00"),
    (dict(method="GPTQ",model="QWEN-3-8B"), "4.68E4 26.79 25.67 42.87 25.84 52.50 50.04 37.29 0.50"),
    (dict(method="QUIP",model="QWEN-3-8B"), "27.61 24.91 31.69 54.89 41.41 59.90 50.12 43.82 0.59"),
    (dict(method="OSTQUANT",model="QWEN-3-8B"), "21.33 34.64 60.02 73.21 50.29 68.50 58.17 57.47 0.78"),
    (dict(method="QUIP#",model="QWEN-3-8B"), "12.38 46.50 68.43 83.12 66.62 74.32 66.30 67.55 0.91"),
    (dict(method="QTIP",model="QWEN-3-8B"), "10.39 52.82 77.31 85.24 70.85 77.26 68.75 72.04 0.97"),
    (dict(method="YAQA",model="QWEN-3-8B"), "10.50 53.16 78.41 83.27 71.41 77.42 69.14 72.14 0.97"),
    (dict(method="AQLM",model="QWEN-3-8B",protocol="2*8 configuration"), "18.26 45.22 72.31 73.73 60.99 73.07 64.33 64.94 0.88"),
    (dict(method="LC-PTQ",model="QWEN-3-8B"), "14.95 45.82 72.35 85.07 63.18 74.16 67.09 67.95 0.92"),
    (dict(method="PV-TUNING",model="QWEN-3-8B"), "10.65 51.79 75.46 83.82 70.44 76.88 67.56 70.99 0.96"),
    (dict(method="LC-QAT",model="QWEN-3-8B"), "10.23 53.75 78.82 82.29 71.37 76.99 69.85 72.18 0.97"),
    (dict(method="FP16",model="QWEN-3-1.7B"), "16.72 43.08 69.69 77.52 60.37 72.14 61.80 64.10 1.00"),
    (dict(method="GPTQ",model="QWEN-3-1.7B"), "2.80E4 25.51 25.88 45.38 25.49 50.60 48.86 36.95 0.58"),
    (dict(method="QUIP",model="QWEN-3-1.7B"), "133.16 24.06 32.45 46.97 30.92 52.61 49.25 39.38 0.61"),
    (dict(method="OSTQUANT",model="QWEN-3-1.7B"), "149.80 25.68 27.86 61.95 28.13 52.56 41.37 39.59 0.62"),
    (dict(method="QUIP#",model="QWEN-3-1.7B"), "26.17 29.86 46.42 61.22 57.47 66.87 57.14 53.16 0.83"),
    (dict(method="AQLM",model="QWEN-3-1.7B",protocol="2*8 configuration"), "40.25 28.24 47.72 69.48 42.42 63.43 56.03 51.22 0.80"),
    (dict(method="LC-PTQ",model="QWEN-3-1.7B"), "29.11 31.91 53.87 67.46 44.99 61.80 54.38 52.40 0.82"),
    (dict(method="QTIP",model="QWEN-3-1.7B"), "18.21 36.09 59.13 76.39 53.36 69.64 58.96 58.93 0.92"),
    (dict(method="YAQA",model="QWEN-3-1.7B"), "17.14 37.03 61.99 78.41 54.83 70.24 59.27 60.30 0.94"),
    (dict(method="PV-TUNING",model="QWEN-3-1.7B"), "17.43 38.99 66.08 58.78 53.79 71.06 59.59 58.05 0.91"),
    (dict(method="LC-QAT",model="QWEN-3-1.7B"), "13.44 41.72 68.18 69.85 58.23 72.69 57.93 61.43 0.96"),
])
table(8, "Table 2",cols,[
    (dict(method="FP16",model="LLAMA-3-8B"), "6.2 57.7 81 83.6 79.5 81 73.9 76.12 1.00"),
    (dict(method="RTN",model="LLAMA-3-8B"), "1.20E6 25.10 27.20 37.80 26.10 49.70 50.50 36.07 0.47"),
    (dict(method="GPTQ",model="LLAMA-3-8B"), "160.00 26.10 27.00 61.60 26.00 50.50 49.70 40.15 0.53"),
    (dict(method="AWQ",model="LLAMA-3-8B"), "1.10E6 27.10 26.00 58.30 26.10 51.40 49.80 39.78 0.52"),
    (dict(method="OMNIQ",model="LLAMA-3-8B"), "7.60E4 22.80 27.30 37.90 25.30 49.50 49.40 35.37 0.46"),
    (dict(method="SPINQUANT",model="LLAMA-3-8B"), "31.20 22.00 32.40 59.00 31.90 53.20 49.90 41.40 0.54"),
    (dict(method="LLM-QAT",model="LLAMA-3-8B",training="100M tokens"), "29.50 35.90 54.80 64.80 58.00 68.00 54.70 56.03 0.74"),
    (dict(method="EFFICIENTQAT",model="LLAMA-3-8B",training="24M tokens"), "9.60 46.80 69.30 75.05 69.00 76.40 66.30 67.14 0.88"),
    (dict(method="PARETOQ",model="LLAMA-3-8B",training="30B tokens"), "8.00 54.50 78.50 76.40 73.80 79.20 70.00 72.07 0.95"),
    (dict(method="LC-QAT",model="LLAMA-3-8B",training="4B tokens"), "9.38 57.94 82.95 77.46 76.67 78.62 66.85 73.42 0.96"),
    (dict(method="FP16",model="LLAMA-3-3B"), "7.70 50.70 72.60 74.60 74.30 78.20 69.20 69.93 1.00"),
    (dict(method="RTN",model="LLAMA-3-3B"), "7.80E5 25.10 26.90 37.80 25.70 50.10 49.60 35.87 0.51"),
    (dict(method="GPTQ",model="LLAMA-3-3B"), "270.00 22.90 28.60 46.40 27.10 50.00 50.10 37.52 0.54"),
    (dict(method="AWQ",model="LLAMA-3-3B"), "6.20E5 27.50 27.30 38.20 26.10 51.10 50.70 36.82 0.53"),
    (dict(method="OMNIQ",model="LLAMA-3-3B"), "6.50E3 24.60 28.30 37.80 25.30 50.50 50.20 36.12 0.52"),
    (dict(method="SPINQUANT",model="LLAMA-3-3B"), "57.40 23.70 28.30 53.20 26.10 51.10 49.00 38.57 0.55"),
    (dict(method="LLM-QAT",model="LLAMA-3-3B",training="100M tokens"), "2.90E5 33.30 49.30 63.50 48.90 65.20 52.20 52.07 0.74"),
    (dict(method="PARETOQ",model="LLAMA-3-3B",training="30B tokens"), "9.10 49.00 73.09 68.80 69.20 76.40 64.40 66.82 0.96"),
    (dict(method="LC-QAT",model="LLAMA-3-3B",training="4B tokens"), "13.20 52.39 78.75 66.51 69.83 76.22 66.30 68.33 0.98"),
],notes="Baselines from ParetoQ evaluation.")
table(8,"Table 3",[dict(method="BitNet",model="BITNET 2B",training="4T tokens"),
             dict(method="LC-QAT",model="LC-QAT 1.7B",training="4B tokens")],[
    (dict(benchmark="OPENBOOKQA"), "41.60 55.20"),
    (dict(benchmark="IFEVAL"), "53.48 58.63"),
    (dict(benchmark="MMLU"), "53.17 46.77"),
    (dict(benchmark="GSM8K"), "58.38 58.61"),
    (dict(benchmark="MATH"), "43.40 39.60"),
    (dict(benchmark="HUMANEVAL"), "38.40 43.29"),
    (dict(benchmark="AVG."), "48.07 50.35"),
],metric="score",direction="higher")
table(9,"Table 4",perf,[
    (dict(method="LC-PTQ"), "45.82 72.35 85.07 63.18 74.16 67.09 67.95 0.92"),
    (dict(method="GPTQ INIT."), "19.62 32.49 39.72 27.28 54.79 51.30 37.53 0.51"),
    (dict(method="RANDOM INIT."), "27.13 25.55 56.88 26.22 51.69 49.57 39.51 0.54"),
],model="Qwen3-8B",protocol="Initialization ablation")
table(9,"Table 5",qa,[
    (dict(method="LC-PTQ"), "31.91 53.87 67.46 44.99 61.80 54.38 52.40"),
    (dict(method="LC-PTQ + PV-TUNING"), "36.69 61.95 57.43 49.95 69.31 56.75 55.35"),
    (dict(method="LC-QAT"), "39.51 64.35 70.43 55.01 71.65 57.54 59.75"),
], model="Qwen-3-1.7B")
coverage("Tables 1–5. Per. preserves the reported performance ratios. Training curves and supplementary speed measurements excluded.")
