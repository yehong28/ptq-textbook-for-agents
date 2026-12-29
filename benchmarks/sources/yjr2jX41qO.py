# Channel-Aware Mixed-Precision Quantization for Efficient Long-Context Inference
models = ["Llama-2-7b-32k-Instruct","Mistral-7b-Instruct-v0.3","Llama-3-8B-Instruct-Gradient-1048k","Llama-3.1-8b-Instruct","Qwen-2.5-14B-Instruct"]
table(8, "Table 1", [dict(metric="Relative KV size",unit="%",direction="lower")] + [
    dict(split=x) for x in "4K 8K 16K 32K 64K 128K Average".split()], [
    (dict(model=models[0], method="Vanilla"), "100 80.36 75.89 61.42 53.82 - - 67.87"),
    (dict(model=models[0], method="ZipCache"), "20.54 65.11 54.87 33.71 13.91 - - 41.90"),
    (dict(model=models[0], method="KIVI"), "19.13 68.34 65.03 53.31 41.31 - - 57.00"),
    (dict(model=models[0], method="KVQuant"), "19.77 70.84 66.28 59.43 49.6 - - 61.54"),
    (dict(model=models[0], method="DuoAttn"), "21.81 59.07 51.38 41.69 23.38 - - 43.88"),
    (dict(model=models[0], method="ChanMix"), "18.34 80.35 74.03 63.82 53.20 - - 67.85"),
    (dict(model=models[1], method="Vanilla"), "100 91.66 87.64 86.96 81.69 - - 86.99"),
    (dict(model=models[1], method="ZipCache"), "20.62 83.31 74.35 64.57 30.66 - - 63.22"),
    (dict(model=models[1], method="KIVI"), "19.19 88.52 83.20 78.07 67.01 - - 79.20"),
    (dict(model=models[1], method="OTT"), "19.40 77.49 70.14 65.57 55.17 - - 67.09"),
    (dict(model=models[1], method="ChanMix"), "19.59 91.55 87.51 86.37 79.98 - - 86.35"),
    (dict(model=models[2], method="Vanilla"), "100 88.73 87.89 81.86 76.86 71.59 70.2 79.52"),
    (dict(model=models[2], method="KVQuant"), "19.77 83.88 81.71 73.08 65.79 62.05 62.18 71.45"),
    (dict(model=models[2], method="ChanMix"), "19.45 87.8 86.4 81.75 76.15 71.7 70.01 78.97"),
    (dict(model=models[3], method="Vanilla"), "100 93.90 85.18 86.21 84.66 82.26 74.59 84.47"),
    (dict(model=models[3], method="ZipCache"), "20.39 87.69 76.31 68.49 60.67 OOM OOM 73.29"),
    (dict(model=models[3], method="KIVI"), "18.90 85.42 80.10 76.07 72.58 68.36 OOM 76.51"),
    (dict(model=models[3], method="DuoAttn"), "20.73 73.11 67.36 62.33 60.82 55.99 34.58 59.03"),
    (dict(model=models[3], method="OTT"), "18.98 90.77 84.19 52.44 2.73 0.00 OOM 46.03"),
    (dict(model=models[3], method="ChanMix"), "19.45 90.64 86.01 83.66 82.68 80.55 69.41 82.16"),
    (dict(model=models[4], method="Vanilla"), "100 97.27 95.53 94.11 92.17 - - 94.77"),
    (dict(model=models[4], method="ChanMix"), "19.45 97.3 95.68 94.14 91.4 - - 94.63"),
], benchmark="RULER", metric="score", direction="higher")
table(8, "Table 2", [dict(metric="Relative KV size",unit="%",direction="lower")] + [
    dict(split=x) for x in "En.Sum En.QA En.MC En.Dia Zh.QA Code.Debug Math.Find PassKey Average".split()], [
    (dict(model=models[0], method="Vanilla"), "100 20.50 12.70 40.17 5.00 18.44 25.63 13.14 27.12 20.34"),
    (dict(model=models[0], method="KIVI"), "18.95 17.41 13.72 43.67 7.50 18.77 25.89 11.71 21.19 19.98"),
    (dict(model=models[0], method="KVQuant"), "19.76 17.57 11.51 41.05 6.50 16.19 27.66 12.29 26.95 19.97"),
    (dict(model=models[0], method="DuoAttn"), "20.96 13.50 16.91 39.74 0.00 11.69 20.05 0.86 15.76 14.81"),
    (dict(model=models[0], method="ChanMix"), "18.23 17.77 13.73 41.05 6.50 19.09 25.63 12.57 22.37 19.84"),
    (dict(model=models[1], method="Vanilla"), "100 23.31 9.39 51.09 8.50 22.99 28.68 25.14 27.12 24.53"),
    (dict(model=models[1], method="KIVI"), "18.95 22.82 9.06 50.66 7.00 23.55 28.43 26.57 27.12 24.40"),
    (dict(model=models[1], method="OTT"), "19.07 21.84 8.91 51.09 7.00 21.72 28.68 26.00 27.12 24.05"),
    (dict(model=models[1], method="ChanMix"), "19.48 21.93 8.66 51.09 7.50 23.43 29.19 26.00 27.12 24.37"),
    (dict(model=models[2], method="Vanilla"), "100 21.24 10.40 68.12 5.00 11.18 24.87 36.86 100.00 34.71"),
    (dict(model=models[2], method="KVQuant"), "19.76 23.75 10.00 66.81 4.50 11.37 24.87 36.86 100.00 34.77"),
    (dict(model=models[2], method="ChanMix"), "19.41 23.02 9.97 66.81 5.00 12.22 24.87 36.57 100.00 34.81"),
    (dict(model=models[3], method="Vanilla"), "100 26.97 10.31 65.50 20.50 13.45 23.35 33.43 100.00 36.69"),
    (dict(model=models[3], method="DuoAttn"), "20.26 19.67 8.12 67.69 11.00 12.49 22.84 34.00 84.75 32.57"),
    (dict(model=models[3], method="ChanMix"), "19.41 24.23 9.41 65.94 16.50 12.93 23.35 33.43 100.00 35.72"),
    (dict(model=models[4], method="Vanilla"), "100 24.32 6.73 59.39 19.00 8.44 37.56 34.29 27.12 27.11"),
    (dict(model=models[4], method="ChanMix"), "19.41 24.66 7.01 60.70 21.50 8.64 37.56 33.43 27.12 27.58"),
], benchmark="InfiniteBench", metric="score", direction="higher")
table(9, "Table 3", [dict(benchmark=x) for x in ["AIME24","AIME25"]], [
    (dict(method="Vanilla"), "43.33 23.33"),
    (dict(method="KIVI"), "26.67 16.67"),
    (dict(method="OTT"), "16.67 20"),
    (dict(method="ChanMix"), "26.67 20"),
], metric="pass@1 accuracy", direction="higher", model=None, notes="No model named in Table 3.")
table(9, "Table 4", [dict(benchmark=x) for x in ["MMLU","MBPP","GSM8K"]], [
    (dict(model=models[1],method="Vanilla"), "60.17 36.4 43.59"),
    (dict(model=models[1],method="KIVI"), "59.82 29.4 39.19"),
    (dict(model=models[1],method="ChanMix"), "60.15 33.4 42.46"),
    (dict(model=models[3],method="Vanilla"), "62.77 47.4 76.19"),
    (dict(model=models[3],method="KIVI", notes="MBPP printed as 44,2 in text extraction."), "62.57 44,2 74.75"),
    (dict(model=models[3],method="ChanMix"), "62.54 47.2 73.54"),
], metric="score", direction="higher")
coverage("Main Tables 1–4. Excludes ablations and plots.")
