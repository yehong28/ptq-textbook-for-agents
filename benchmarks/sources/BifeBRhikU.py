# BifeBRhikU  PB-LLM: P ARTIALLY B INARIZED L ARGE L ANGUAGE

table(6, "Table 1", [
    {"method":"RTN Magnitude"},
    {"method":"RTN Hessian"},
    {"method":"PB-GPTQ Magnitude"},
    {"method":"PB-GPTQ Hessian"},
    {"method":"PB-GPTQ Magnitude g=128","group_size":"128"},
    {"method":"PB-GPTQ Hessian g=128","group_size":"128"},
], [
    ({"mixed_precision":"Salient fraction 50%"}, "24.5675 20.2512 18.3674 17.7567 18.0293 17.6000"),
    ({"mixed_precision":"Salient fraction 20%"}, "5892.0898 2109.8522 46.4093 42.1157 57.2164 45.9811"),
    ({"mixed_precision":"Salient fraction 10%"}, "4889.0385 7508.7788 895.0322 165.6767 1230.8537 157.8825"),
    ({"mixed_precision":"Salient fraction 5%"}, "8023.1132 6173.1611 2880.6157 528.4877 2662.7114 646.3616"),
],
    model="OPT-1.3B",
    benchmark="C4",
    metric="Perplexity",
    direction="lower")

table(9, "Table 2", [
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"OBQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Common Sense Reasoning","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP LLaMA-7B"}, "76.8 79.3 76.1 70.0 73.0 48.0 57.6 68.7"),
    ({"method":"RTN","protocol":"4-bit setting"}, "71.2 77.3 72.7 66.9 68.8 46.4 52.8 65.2"),
    ({"method":"SmoothQuant","protocol":"4-bit setting"}, "67.7 76.0 69.4 66.7 66.9 43.0 50.6 63.0"),
    ({"method":"LLM-QAT","protocol":"4-bit setting"}, "75.5 78.3 74.0 69.0 70.0 45.0 55.4 66.6"),
    ({"method":"PB-GPTQ 10%","protocol":"4-bit setting"}, "62.3 55.9 27.7 49.3 29.3 20.1 10.6 36.5"),
    ({"method":"PB-GPTQ 30%","protocol":"4-bit setting"}, "73.5 74.9 47.5 64.9 61.3 32.4 25.2 54.2"),
    ({"method":"PB-LLM 10%","protocol":"4-bit setting"}, "68.9 67.8 68.1 67.4 58.7 42.9 50.6 60.6"),
    ({"method":"PB-LLM 30%","protocol":"4-bit setting"}, "75.7 78.0 74.3 69.7 69.0 45.6 55.8 66.9"),
],
    shots="0",
    model="LLaMA-7B")

table(9, "Table 3", [
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"WIKI","metric":"Perplexity","direction":"lower"},
    {"benchmark":"PTB","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"FP"}, "7.3435 5.6770 41.1509"),
    ({"method":"GPTQ 4b"}, "8.6977 8.1368 57.9951"),
    ({"method":"SparseGPT 50%"}, "15.5949 12.829483 505.1396"),
    ({"method":"PB-GPTQ 50%"}, "8.1466 6.3089 54.8674"),
    ({"method":"PB-GPTQ 20%"}, "20.6057 17.1929 280.4353"),
    ({"method":"PB-GPTQ 10%"}, "72.1115 85.7838 708.4120"),
    ({"method":"PB-GPTQ 5%"}, "401.6475 619.1054 1687.1815"),
],
    model="LLaMA-7b")

coverage("Tables 1–3 include all salience fractions, zero-shot tasks and PTQ perplexities. The percentage labels on partial binarization specify salient weights. Figures are omitted.")
