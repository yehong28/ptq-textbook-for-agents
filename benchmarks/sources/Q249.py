# Q249  ProjQ: Project-and-Quantize for Adapter-Aware LLM Compression

table(7, "Table 1", [
    {"model":"LLaMA2 7B"},
    {"model":"LLaMA2 13B"},
    {"model":"Qwen2.5-Ins 7B"},
    {"model":"Qwen2.5-Ins 14B"},
    {"model":"Qwen2.5-Ins 32B"},
    {"model":"Qwen3 4B"},
    {"model":"Qwen3 8B"},
    {"model":"Qwen3 32B"},
], [
    ({"method":"GPTQ+SVD-LLM"}, "26.26 14.50 62.27 28.94 16.96 88.43 52.65 26.24"),
    ({"method":"AWQ+SVD-LLM"}, "1.7e+5 9.5e+4 NAN NAN – – – –"),
    ({"method":"CALDERA"}, "21.59 13.56 50.57 23.33 – 96.90 39.36 –"),
    ({"method":"LoftQ"}, "28.77 14.14 34.17 31.74 16.95 105.34 54.71 25.71"),
    ({"method":"ProjQ"}, "21.50 12.48 33.50 22.22 14.33 83.64 42.02 20.74"),
],
    benchmark="C4",
    metric="Perplexity",
    direction="lower",
    weight_bits="2",
    protocol="ra = rd = 64")

table(7, "Table 1", [
    {"model":"LLaMA2 7B"},
    {"model":"LLaMA2 13B"},
    {"model":"Qwen2.5-Ins 7B"},
    {"model":"Qwen2.5-Ins 14B"},
    {"model":"Qwen2.5-Ins 32B"},
    {"model":"Qwen3 4B"},
    {"model":"Qwen3 8B"},
    {"model":"Qwen3 32B"},
], [
    ({"method":"GPTQ+SVD-LLM"}, "28.81 13.76 92.21 27.51 15.30 116.56 76.19 33.69"),
    ({"method":"AWQ+SVD-LLM"}, "2.2e+5 1.2e+5 NAN NAN – – – –"),
    ({"method":"CALDERA"}, "23.82 12.99 70.52 22.78 – 116.61 49.36 –"),
    ({"method":"LoftQ"}, "30.02 12.80 40.36 28.10 15.46 140.70 62.38 33.01"),
    ({"method":"ProjQ"}, "22.42 11.56 38.66 21.50 12.45 101.22 48.75 21.18"),
],
    benchmark="WikiText",
    metric="Perplexity",
    direction="lower",
    weight_bits="2",
    protocol="ra = rd = 64")

table(7, "Table 1", [
    {"model":"LLaMA2 7B"},
    {"model":"LLaMA2 13B"},
    {"model":"Qwen2.5-Ins 7B"},
    {"model":"Qwen2.5-Ins 14B"},
    {"model":"Qwen2.5-Ins 32B"},
    {"model":"Qwen3 4B"},
    {"model":"Qwen3 8B"},
    {"model":"Qwen3 32B"},
], [
    ({"method":"GPTQ+SVD-LLM"}, "45.33 52.97 40.96 46.28 49.77 38.38 39.55 44.09"),
    ({"method":"AWQ+SVD-LLM"}, "36.61 37.82 37.51 36.67 – – – –"),
    ({"method":"CALDERA"}, "46.85 54.02 42.50 47.78 – 38.90 41.15 –"),
    ({"method":"LoftQ"}, "45.19 53.82 43.90 46.10 53.42 38.81 40.98 44.88"),
    ({"method":"ProjQ"}, "47.82 55.58 44.44 47.68 55.05 39.28 41.96 47.23"),
],
    benchmark="Common Sense",
    metric="Average accuracy",
    unit="%",
    direction="higher",
    weight_bits="2",
    protocol="ra = rd = 64")

table(8, "Table 2", [
    {"model":"LLaMA2 7B"},
    {"model":"Qwen2.5-Ins 7B"},
    {"model":"LLaMA2 13B"},
    {"model":"Qwen2.5-Ins 14B"},
], [
    ({"weight_bits":"16","method":"FP16"}, "68.07 69.84 70.61 73.44"),
    ({"weight_bits":"2","method":"QLoRA(GPTQ)"}, "57.06 59.66 - -"),
    ({"weight_bits":"2","method":"QLoRA(RTN)"}, "54.64 56.64 - -"),
    ({"weight_bits":"2","method":"LoftQ"}, "54.78 58.86 60.25 59.08"),
    ({"weight_bits":"2","method":"ProjQ"}, "57.59 59.88 61.84 59.85"),
    ({"weight_bits":"3","method":"QLoRA(GPTQ)"}, "66.15 65.08 - -"),
    ({"weight_bits":"3","method":"QLoRA(RTN)"}, "66.56 64.91 - -"),
    ({"weight_bits":"3","method":"LoftQ"}, "66.38 64.67 69.10 69.89"),
    ({"weight_bits":"3","method":"ProjQ"}, "67.13 68.33 69.91 71.61"),
],
    benchmark="Common Sense",
    metric="Average accuracy",
    unit="%",
    direction="higher",
    training="Fine-tuning")

table(8, "Table 2", [
    {"model":"LLaMA2 7B"},
    {"model":"Qwen2.5-Ins 7B"},
    {"model":"LLaMA2 13B"},
    {"model":"Qwen2.5-Ins 14B"},
], [
    ({"weight_bits":"16","method":"FP16"}, "5.18 7.16 4.66 5.97"),
    ({"weight_bits":"2","method":"QLoRA"}, "8.73 13.13 - -"),
    ({"weight_bits":"2","method":"LoftQ"}, "9.14 13.15 7.33 12.17"),
    ({"weight_bits":"2","method":"ProjQ"}, "8.17 12.85 6.44 12.01"),
    ({"weight_bits":"3","method":"QLoRA"}, "6.13 8.93 - -"),
    ({"weight_bits":"3","method":"LoftQ"}, "6.20 8.82 5.09 7.31"),
    ({"weight_bits":"3","method":"ProjQ"}, "5.69 8.02 4.98 7.08"),
],
    benchmark="WikiText-2",
    metric="Perplexity",
    direction="lower",
    training="Fine-tuning")

table(8, "Table 2", [
    {"model":"LLaMA2 7B"},
    {"model":"Qwen2.5-Ins 7B"},
    {"model":"LLaMA2 13B"},
    {"model":"Qwen2.5-Ins 14B"},
], [
    ({"weight_bits":"16","method":"FP16"}, "38.42 70.89 46.63 82.52"),
    ({"weight_bits":"2","method":"QLoRA"}, "22.29 44.73 - -"),
    ({"weight_bits":"2","method":"LoftQ"}, "22.52 46.85 30.98 51.25"),
    ({"weight_bits":"2","method":"ProjQ"}, "22.90 47.16 31.25 51.11"),
    ({"weight_bits":"3","method":"QLoRA"}, "36.03 69.52 - -"),
    ({"weight_bits":"3","method":"LoftQ"}, "37.68 70.02 45.03 78.39"),
    ({"weight_bits":"3","method":"ProjQ"}, "35.18 70.81 46.07 81.50"),
],
    benchmark="GSM8K",
    metric="Average accuracy",
    unit="%",
    direction="higher",
    training="Fine-tuning")

coverage("Tables 1 and 2 include both NLU and fine-tuning panels, preserving NAN as printed. Error-compensation ablations and appendices are omitted.")
