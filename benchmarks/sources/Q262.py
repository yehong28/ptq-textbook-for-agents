# Q262  MixFP4: Enhancing NVFP4 with Adaptive FP4/INT4 Block Representations

table(7, "Table 3", [
    {"model":"Llama-3.2-1B","protocol":"Original"},
    {"model":"Llama-3.2-1B","protocol":"+RHT"},
    {"model":"Llama-3.1-8B","protocol":"Original"},
    {"model":"Llama-3.1-8B","protocol":"+RHT"},
    {"model":"Qwen3-4B","protocol":"Original"},
    {"model":"Qwen3-4B","protocol":"+RHT"},
    {"model":"Qwen3-8B","protocol":"Original"},
    {"model":"Qwen3-8B","protocol":"+RHT"},
    {"model":"Qwen3-14B","protocol":"Original"},
    {"model":"Qwen3-14B","protocol":"+RHT"},
    {"model":"Mamba-1.4B"},
    {"model":"Mamba-2.8B"},
], [
    ({"method":"BF16"}, "11.57 11.56 7.33 7.33 16.45 16.46 12.21 12.22 10.78 10.79 13.58 11.79"),
    ({"method":"NVFP4"}, "13.90 15.09 8.26 8.55 17.34 19.22 12.74 13.57 11.31 11.62 14.56 12.44"),
    ({"method":"NVINT4"}, "14.79 13.99 8.37 8.23 18.88 18.11 12.73 12.94 11.31 11.21 14.88 12.55"),
    ({"method":"4/6"}, "13.60 14.19 8.15 8.29 17.61 18.32 12.56 13.48 11.21 11.36 14.45 12.34"),
    ({"method":"MixFP4"}, "13.48 13.53 8.06 8.10 17.42 18.60 12.39 12.77 11.03 11.44 14.38 12.27"),
],
    benchmark="WikiText",
    metric="Word perplexity",
    direction="lower",
    notes="Round-to-nearest quantization. +RHT denotes random Hadamard transform.")

table(7, "Table 4", [
    {"benchmark":"WikiText","metric":"Word perplexity","direction":"lower"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16"}, "11.57 36.71 36.43 60.31 63.70 74.65 54.36"),
    ({"method":"SmoothQuant","format":"NVFP4"}, "13.85 29.59 34.22 55.93 59.78 72.03 50.31"),
    ({"method":"SmoothQuant","format":"4/6"}, "13.50 28.41 34.04 55.81 59.72 70.89 49.78"),
    ({"method":"SmoothQuant","format":"MixFP4"}, "13.38 31.70 33.45 55.26 60.37 72.42 50.64"),
    ({"method":"GPTQ","format":"NVFP4"}, "13.24 30.69 33.96 56.36 59.85 72.96 50.76"),
    ({"method":"GPTQ","format":"4/6"}, "13.04 31.84 34.81 57.70 60.11 71.33 51.16"),
    ({"method":"GPTQ","format":"MixFP4"}, "12.91 30.96 34.13 57.01 59.75 72.87 50.97"),
    ({"method":"SpinQuant","format":"NVFP4"}, "14.44 29.35 33.11 53.96 58.93 68.44 48.76"),
    ({"method":"SpinQuant","format":"4/6"}, "13.69 27.05 33.96 55.18 59.18 69.53 48.98"),
    ({"method":"SpinQuant","format":"MixFP4"}, "13.38 27.92 32.59 57.07 60.24 69.04 49.37"),
],
    model="Llama-3.2-1B")

table(7, "Table 4", [
    {"benchmark":"WikiText","metric":"Word perplexity","direction":"lower"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16"}, "7.33 63.38 53.24 81.10 78.92 81.07 71.54"),
    ({"method":"SmoothQuant","format":"NVFP4"}, "8.22 60.53 50.17 76.68 77.36 79.71 68.89"),
    ({"method":"SmoothQuant","format":"4/6"}, "8.10 59.67 51.54 78.16 77.64 80.30 69.46"),
    ({"method":"SmoothQuant","format":"MixFP4"}, "8.03 60.79 50.26 78.11 77.96 79.65 69.35"),
    ({"method":"GPTQ","format":"NVFP4"}, "8.24 59.93 49.83 75.00 77.46 79.82 68.41"),
    ({"method":"GPTQ","format":"4/6"}, "8.16 60.60 51.19 79.04 77.86 80.09 69.76"),
    ({"method":"GPTQ","format":"MixFP4"}, "8.05 60.67 50.60 76.73 77.96 79.92 69.18"),
    ({"method":"SpinQuant","format":"NVFP4"}, "8.66 55.85 50.34 77.61 76.33 78.35 67.70"),
    ({"method":"SpinQuant","format":"4/6"}, "8.43 58.59 50.34 76.73 76.76 78.02 68.09"),
    ({"method":"SpinQuant","format":"MixFP4"}, "8.26 59.36 52.73 77.74 77.38 78.84 69.21"),
],
    model="Llama-3.1-8B")

table(7, "Table 4", [
    {"benchmark":"WikiText","metric":"Word perplexity","direction":"lower"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16"}, "16.45 68.35 53.92 78.41 68.44 75.19 68.86"),
    ({"method":"SmoothQuant","format":"NVFP4"}, "17.90 65.65 49.40 72.31 65.92 73.78 65.41"),
    ({"method":"SmoothQuant","format":"4/6"}, "17.66 65.99 50.00 73.36 66.58 74.10 66.01"),
    ({"method":"SmoothQuant","format":"MixFP4"}, "17.52 66.98 51.11 76.05 66.90 73.56 66.92"),
    ({"method":"GPTQ","format":"NVFP4"}, "17.20 65.99 49.32 73.40 66.06 73.07 65.57"),
    ({"method":"GPTQ","format":"4/6"}, "17.08 66.19 50.85 74.45 66.35 73.45 66.26"),
    ({"method":"GPTQ","format":"MixFP4"}, "17.13 66.27 50.85 75.08 66.97 74.43 66.72"),
],
    model="Qwen3-4B")

table(7, "Table 4", [
    {"benchmark":"WikiText","metric":"Word perplexity","direction":"lower"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"BF16"}, "12.21 73.00 56.14 80.68 74.87 77.53 72.44"),
    ({"method":"SmoothQuant","format":"NVFP4"}, "12.72 71.13 54.86 80.18 73.09 75.95 71.04"),
    ({"method":"SmoothQuant","format":"4/6"}, "12.72 70.80 54.86 78.70 73.58 76.39 70.87"),
    ({"method":"SmoothQuant","format":"MixFP4"}, "12.48 71.42 55.55 79.55 73.75 76.28 71.31"),
    ({"method":"GPTQ","format":"NVFP4"}, "12.68 71.31 54.27 80.47 72.92 76.50 71.09"),
    ({"method":"GPTQ","format":"4/6"}, "12.60 71.56 56.91 79.17 73.33 76.17 71.43"),
    ({"method":"GPTQ","format":"MixFP4"}, "12.44 71.04 55.63 78.75 73.46 76.12 71.00"),
    ({"method":"SpinQuant","format":"NVFP4"}, "13.12 67.50 50.26 73.44 70.47 74.32 67.20"),
    ({"method":"SpinQuant","format":"4/6"}, "12.96 69.14 51.19 72.90 71.97 72.80 67.60"),
    ({"method":"SpinQuant","format":"MixFP4"}, "12.98 70.45 53.33 77.99 72.66 74.48 69.78"),
],
    model="Qwen3-8B")

coverage("Tables 3 and 4 cover round-to-nearest and PTQ including every printed model and format panel. Hardware and sensitivity tables are omitted.")
