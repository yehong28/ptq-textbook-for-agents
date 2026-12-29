# Q252  Attn-QAT: 4-Bit Attention With Quantization-Aware Training

table(8, "Table 3", [
    {"benchmark":"MMLU-Redux","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"IFeval","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"GPQA-Diamond","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"MATH-500","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Score","unit":"%","direction":"higher"},
], [
    ({"model":"Qwen3-14B","method":"BF16"}, "0.8316 0.7107 0.4495 0.8060 0.9295"),
    ({"model":"Qwen3-14B","method":"FP4 w. Attn-QAT"}, "0.8392 0.7306 0.4394 0.7840 0.9098"),
    ({"model":"Llama 3.1-70B","method":"BF16"}, "0.7928 0.8637 0.4091 0.5300 0.8840"),
    ({"model":"Llama 3.1-70B","method":"FP4 w. Attn-QAT"}, "0.7823 0.8532 0.3838 0.5120 0.8673"),
],
    training="LLM fine-tuning")

table(8, "Table 4", [
    {"benchmark":"MMLU","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"ARC-c","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"WikiText","metric":"WikiText score","direction":"lower"},
], [
    ({"model":"Qwen3-14B","method":"BF16"}, "0.8044 0.7403 0.5922 0.8140 0.8215 0.5700"),
    ({"model":"Qwen3-14B","method":"FP4"}, "0.7965 0.7214 0.5734 0.8050 0.8052 0.5763"),
    ({"model":"Qwen3-14B","method":"Attn-QAT"}, "0.7984 0.7585 0.6084 0.8034 0.8188 0.5778"),
    ({"model":"Llama 3.1-70B","method":"BF16"}, "0.7881 0.8161 0.6135 0.8575 0.8422 0.2838"),
    ({"model":"Llama 3.1-70B","method":"FP4"}, "0.7577 0.7656 0.6015 0.8463 0.8308 0.3275"),
    ({"model":"Llama 3.1-70B","method":"Attn-QAT"}, "0.7773 0.7940 0.6153 0.8557 0.8351 0.3076"),
],
    training="Continued pretraining")

coverage("Tables 3 and 4 cover fine-tuning and continued pretraining. The WikiText header gives direction but no metric name. Video evaluations are outside this extraction.")
