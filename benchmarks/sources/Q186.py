# Q186  GSRQ: Gain-Shape Residual Quantization for Sub-1-bit KV Cache

table(7, "Table 1", [
    {"model":"LLaMA-2-7B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2-7B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3-8B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3-8B","benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"model":"Mistral-7B-v0.1","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"Mistral-7B-v0.1","benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"FP16","kv_bits":"16"}, "5.12 6.63 5.54 7.10 4.73 5.66"),
    ({"method":"CQ","kv_bits":"2"}, "5.42 7.23 6.09 18.71 5.11 6.17"),
    ({"method":"ANTKV","kv_bits":"2"}, "5.51 7.45 6.10 16.96 5.08 6.18"),
    ({"method":"GSRQ","kv_bits":"2"}, "5.34 6.88 5.91 7.43 4.98 5.80"),
    ({"method":"CQ","kv_bits":"1"}, "7.75 12.49 9.56 81.74 7.25 9.89"),
    ({"method":"ANTKV","kv_bits":"1"}, "7.92 13.01 9.62 74.47 7.32 10.51"),
    ({"method":"GSRQ","kv_bits":"1"}, "6.11 7.93 7.20 8.92 6.11 6.53"),
    ({"method":"CQ","kv_bits":"0.75"}, "8.39 14.32 11.18 72.05 7.64 11.72"),
    ({"method":"ANTKV","kv_bits":"0.75"}, "8.21 14.27 10.41 66.28 7.41 11.72"),
    ({"method":"GSRQ","kv_bits":"0.75"}, "6.81 8.99 8.46 10.73 7.14 7.38"),
    ({"method":"CQ","kv_bits":"0.375"}, "14.82 33.59 22.80 103.5 13.20 26.34"),
    ({"method":"ANTKV","kv_bits":"0.375"}, "13.37 30.51 17.70 103.5 11.65 23.98"),
    ({"method":"GSRQ","kv_bits":"0.375"}, "9.42 14.19 12.77 20.17 10.07 11.08"),
],
    split="validation")

table(8, "Table 3", [
    {"split":"NarrativeQA"},
    {"split":"Qasper"},
    {"split":"MultiFieldQA"},
    {"split":"QMSum"},
    {"split":"MuSiQue"},
    {"split":"TriviaQA"},
    {"split":"SAMSum"},
    {"split":"Average"},
], [
    ({"method":"FP16","kv_bits":"16"}, "23.94 39.66 41.52 23.03 22.24 90.11 41.64 40.30"),
    ({"method":"KIVI-2","kv_bits":"2.25"}, "23.00 34.97 38.96 22.37 20.68 90.05 41.12 38.73"),
    ({"method":"VQLLM","kv_bits":"2.00"}, "17.41 32.65 38.55 22.07 19.22 87.42 39.52 36.69"),
    ({"method":"GSRQ","kv_bits":"2.00"}, "21.20 36.92 40.79 22.81 24.33 89.20 42.12 39.62"),
    ({"method":"KIVI-1","kv_bits":"1.25"}, "2.18 3.12 5.06 7.29 2.43 15.91 5.82 5.97"),
    ({"method":"VQLLM","kv_bits":"1.00"}, "1.26 4.04 8.76 16.17 2.12 35.40 11.69 11.34"),
    ({"method":"GSRQ","kv_bits":"1.00"}, "18.59 28.73 30.42 20.83 17.08 83.41 35.72 33.54"),
    ({"method":"GSRQ","kv_bits":"0.75"}, "19.71 18.31 28.92 20.12 13.51 76.3 31.19 29.72"),
],
    benchmark="LongBench",
    metric="Score",
    direction="higher",
    model="LLaMA-3-8B-Instruct")

table(8, "Table 4", [
    {"model":"LLaMA-3-8B-Instruct"},
    {"model":"Mistral-7B-Instruct-v0.1"},
], [
    ({"method":"FP16","kv_bits":"16"}, "76.19 33.43"),
    ({"method":"VQLLM","kv_bits":"2.00"}, "55.65 27.90"),
    ({"method":"GSRQ","kv_bits":"2.00"}, "65.73 28.13"),
    ({"method":"VQLLM","kv_bits":"1.00"}, "2.27 3.94"),
    ({"method":"GSRQ","kv_bits":"1.00"}, "26.16 13.65"),
],
    benchmark="GSM8K",
    metric="Exact match accuracy",
    unit="%",
    direction="higher")

table(8, "Table 5", [
    {"benchmark":"MATH-500"},
    {"benchmark":"RULER"},
], [
    ({"method":"FP16","kv_bits":"16"}, "20.4 96.0"),
    ({"method":"KIVI","kv_bits":"2"}, "15.8 94.0"),
    ({"method":"VQLLM","kv_bits":"2"}, "13.4 94.0"),
    ({"method":"GSRQ","kv_bits":"2"}, "19.0 96.0"),
    ({"method":"KIVI","kv_bits":"1"}, "0.8 13.0"),
    ({"method":"VQLLM","kv_bits":"1"}, "0.2 20.0"),
    ({"method":"GSRQ","kv_bits":"1"}, "14.2 72.0"),
],
    model="LLaMA-3-8B-Instruct",
    metric="Score",
    direction="higher")

table(9, "Table 7", [
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"TruthfulQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MathQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Seven tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FP16","kv_bits":"16"}, "26.79 26.37 45.79 50.43 31.94 62.02 24.46 38.26"),
    ({"method":"VQLLM","kv_bits":"2"}, "22.18 25.88 51.64 50.67 25.47 56.86 22.35 36.44"),
    ({"method":"GSRQ","kv_bits":"2"}, "23.89 29.91 45.65 53.91 29.47 73.23 29.18 40.75"),
    ({"method":"VQLLM","kv_bits":"1"}, "22.70 24.11 51.09 50.04 25.72 53.92 20.30 35.41"),
    ({"method":"GSRQ","kv_bits":"1"}, "21.50 26.19 48.82 54.14 27.47 66.38 24.52 38.43"),
    ({"method":"GSRQ","kv_bits":"0.75"}, "22.95 25.87 50.51 51.85 26.86 65.40 22.48 37.99"),
],
    model="Qwen3-8B",
    shots="Few-shot")

table(9, "Table 8", [
    {"split":"NarrativeQA"},
    {"split":"Qasper"},
    {"split":"MultiFieldQA"},
    {"split":"QMSum"},
    {"split":"MuSiQue"},
    {"split":"TriviaQA"},
    {"split":"SAMSum"},
    {"split":"Average"},
], [
    ({"method":"FP16","kv_bits":"16"}, "22.90 47.39 54.22 22.60 30.31 88.04 39.67 43.59"),
    ({"method":"VQLLM","kv_bits":"2.00"}, "23.38 42.20 46.46 22.14 21.14 77.12 36.85 38.47"),
    ({"method":"GSRQ","kv_bits":"2.00"}, "21.96 44.88 48.24 22.67 24.42 75.30 38.27 39.39"),
    ({"method":"VQLLM","kv_bits":"1.00"}, "6.99 15.73 24.41 18.35 3.73 11.43 4.96 12.23"),
    ({"method":"GSRQ","kv_bits":"1.00"}, "18.56 30.28 40.77 21.48 11.88 8.17 10.35 20.21"),
    ({"method":"GSRQ","kv_bits":"0.75"}, "12.39 17.42 29.70 21.11 5.46 7.91 8.83 14.96"),
],
    benchmark="LongBench",
    metric="Score",
    direction="higher",
    model="Qwen3-8B")

table(9, "Table 9", [
    {"benchmark":"AIME24"},
    {"benchmark":"AIME25"},
], [
    ({"method":"FP16","kv_bits":"16"}, "20.0 23.3"),
    ({"method":"VQLLM","kv_bits":"2"}, "13.3 13.3"),
    ({"method":"GSRQ","kv_bits":"2"}, "20.0 16.7"),
],
    model="Qwen3-8B",
    metric="Score",
    direction="higher")

table(9, "Table 10", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"FP16","kv_bits":"16"}, "8.55 8.59"),
    ({"method":"VQLLM","kv_bits":"2"}, "9.05 9.00"),
    ({"method":"GSRQ","kv_bits":"2"}, "8.88 8.80"),
    ({"method":"VQLLM","kv_bits":"1"}, "15.79 13.52"),
    ({"method":"GSRQ","kv_bits":"1"}, "10.22 9.84"),
],
    model="Qwen3-8B")

table(8, "Table 6", [
    {"protocol":"Both"},
    {"protocol":"Key"},
    {"protocol":"Value"},
], [
    ({"method":"STANDARD KM"}, "19.50 7.28 12.30"),
    ({"method":"UNWEIGHTED-GSKM"}, "12.77 6.87 8.88"),
    ({"method":"RAW-WEIGHTED-GSKM"}, "13.57 6.90 9.35"),
    ({"method":"LOG-WEIGHTED-GSKM"}, "12.49 6.82 8.78"),
],
    benchmark="WikiText-2",
    metric="Perplexity",
    direction="lower",
    model="LLaMA-3-8B",
    kv_bits="0.375")

coverage("Tables 1 and 3–10 include perplexity, LongBench, downstream tasks and codebook ablations. Table 2 lacks an explicit model label in its caption and is excluded. Appendix tables remain outside this extraction.")
