# Q220  Block Rotation is All You Need for MXFP4 Quantization

table(3, "Table 1", [
    {"model":"LLaMA-2 7B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2 7B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-2 13B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2 13B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA 3 8B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA 3 8B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA 3.2 1B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA 3.2 1B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA 3.2 3B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA 3.2 3B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Mistral 7B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"Mistral 7B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16","format":"FP16"}, "5.47 62.59 4.88 64.89 6.14 65.85 9.75 53.81 7.81 61.60 5.25 66.73"),
    ({"method":"BINT4","format":"BINT4"}, "5.94 61.30 5.16 63.32 7.40 63.12 13.56 48.36 9.29 57.47 5.63 65.28"),
    ({"method":"RTN","format":"MXFP4"}, "7.08 57.26 5.90 61.40 8.23 60.61 15.91 46.89 10.27 55.22 6.56 62.86"),
    ({"method":"GPTQ","format":"MXFP4"}, "6.56 59.27 5.41 62.91 7.68 61.48 13.35 48.52 9.50 55.40 6.00 63.34"),
    ({"method":"SmoothQuant","format":"MXFP4"}, "7.04 57.18 5.73 61.52 8.11 61.22 16.86 46.48 10.38 55.05 6.49 62.96"),
    ({"method":"QuaRot","format":"MXFP4"}, "13.09 50.32 7.03 59.09 9.56 59.26 17.86 45.42 13.36 51.60 6.65 60.33"),
    ({"method":"QuaRot+","format":"MXFP4"}, "6.29 58.35 5.57 61.57 7.68 61.57 12.78 48.83 9.92 55.91 5.73 63.66"),
    ({"method":"OmniQuant","format":"MXFP4"}, "6.56 56.67 5.43 61.89 8.16 60.47 14.32 48.17 9.85 55.76 6.37 61.82"),
    ({"method":"SpinQuant","format":"MXFP4"}, "5.99 59.24 5.20 62.78 7.62 61.93 12.72 49.09 9.85 56.19 5.68 63.79"),
])

table(9, "Table 2", [
    {"model":"LLaMA 3 8B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA 3 8B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA 3.2 1B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA 3.2 1B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA 3.2 3B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA 3.2 3B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Mistral 7B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"Mistral 7B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Qwen2.5 1.5B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen2.5 1.5B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Qwen2.5 3B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen2.5 3B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16","format":"FP16"}, "6.14 65.85 9.75 53.81 7.81 61.60 5.25 66.73 9.87 58.83 8.03 61.91"),
    ({"method":"BINT4","format":"BINT4"}, "7.40 63.12 13.56 48.36 9.29 57.47 5.63 65.28 13.98 53.98 10.32 58.03"),
    ({"method":"RTN","format":"MXFP4"}, "8.23 60.61 15.91 46.89 10.27 55.22 6.56 62.86 16.61 52.69 11.03 57.77"),
    ({"method":"GPTQ","format":"MXFP4"}, "7.68 61.48 13.35 48.52 9.50 55.40 6.00 63.34 13.94 53.13 10.20 58.23"),
    ({"method":"QuaRot+","format":"MXFP4"}, "7.68 61.57 12.78 48.83 9.92 55.91 5.73 63.66 12.80 53.50 9.65 58.27"),
    ({"method":"BRQ","format":"MXFP4"}, "7.14 63.54 11.95 49.87 9.41 56.88 5.59 64.19 12.15 54.83 9.48 59.68"),
],
    protocol="Without optimization")

table(9, "Table 3", [
    {"model":"LLaMA 3 8B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA 3 8B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA 3.2 1B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA 3.2 1B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA 3.2 3B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA 3.2 3B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Mistral 7B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"Mistral 7B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Qwen2.5 1.5B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen2.5 1.5B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"Qwen2.5 3B","benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"model":"Qwen2.5 3B","benchmark":"Zero-shot tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16","format":"FP16"}, "6.14 65.85 9.75 53.81 7.81 61.60 5.25 66.73 9.87 58.83 8.03 61.91"),
    ({"method":"SpinQuant","format":"MXFP4"}, "7.62 61.93 12.72 49.09 9.85 56.19 5.68 63.79 12.64 53.57 9.58 59.09"),
    ({"method":"BRQ","format":"MXFP4"}, "7.14 63.54 11.95 49.87 9.41 56.88 5.59 64.19 12.15 54.83 9.48 59.68"),
    ({"method":"BRQSpin","format":"MXFP4"}, "7.13 63.39 11.93 50.00 9.08 57.29 5.57 64.26 11.95 55.07 9.46 59.65"),
],
    protocol="Optimized and random rotations compared")

coverage("Tables 1–3 include WikiText perplexity and reported average accuracy. Latency and appendix results are excluded.")
