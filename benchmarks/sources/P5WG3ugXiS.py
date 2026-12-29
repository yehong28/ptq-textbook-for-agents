# P5WG3ugXiS  Under review as a conference paper at ICLR 2027

table(6, "Table 1", [
    {"benchmark":"Nemotron-CC","metric":"Validation cross-entropy","direction":"lower"},
    {"benchmark":"RULER-4K","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"RULER-8K","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"Extraction","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"TriviaQA","metric":"Exact match","unit":"%","direction":"higher","shots":"5"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"CS9","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"BF16/FP32 MP"}, "1.4178±0.0004 61.5±3.0 52.3±2.3 65.7±2.0 15.5±0.2 35.4±1.4 58.8±0.2"),
    ({"method":"cuDNN/TE FP8"}, "1.6105±0.0600 38.8±3.9 31.0±3.9 57.4±1.9 7.0±1.9 28.5±1.0 53.2±1.5"),
    ({"method":"Naive FP8 (Stale Delta)"}, "1.8970±0.0296 24.8±0.3 19.8±2.1 44.7±2.8 2.7±0.1 26.3±0.1 47.0±0.9"),
    ({"method":"Naive FP8 (Consistent dO)"}, "1.4667±0.0175 54.4±3.0 43.2±2.3 63.6±2.1 12.9±0.8 33.0±0.5 57.3±0.5"),
    ({"method":"Delta-Matching (ours)"}, "1.4162±0.0006 61.4±1.2 47.8±0.5 68.0±0.5 15.6±0.2 34.0±0.7 59.0±0.2"),
],
    model="GDN/GQA 1.67B",
    notes="Mean ± SE over two seeds. BF16 evaluation with FlashAttention-2.")

table(6, "Table 1", [
    {"benchmark":"LAMBADA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-Easy","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"SciQ","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"OpenBookQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"COPA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-Challenge","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"BF16/FP32 MP"}, "45.7±0.4 57.0±0.3 72.2±0.1 63.1±1.5 89.4±0.7 37.0±0.6 57.7±0.9 70.5±0.5 36.7±0.1"),
    ({"method":"cuDNN/TE FP8"}, "33.1±2.9 47.0±2.7 68.9±1.1 56.7±0.8 83.0±1.3 34.8±2.2 53.8±0.9 69.5±0.5 32.1±0.9"),
    ({"method":"Naive FP8 (Stale Delta)"}, "24.2±0.9 35.6±0.8 63.5±0.8 46.7±0.1 77.3±1.3 30.8±0.8 52.7±0.0 65.0±3.0 26.8±0.6"),
    ({"method":"Naive FP8 (Consistent dO)"}, "42.8±1.0 54.3±0.8 70.9±1.0 60.4±0.4 88.8±0.6 35.6±2.2 57.7±0.4 70.5±1.5 34.6±0.4"),
    ({"method":"Delta-Matching (ours)"}, "46.7±0.2 57.2±0.1 72.4±0.0 62.4±0.1 89.8±0.1 37.1±0.9 57.9±1.1 71.0±1.0 36.3±0.9"),
],
    model="GDN/GQA 1.67B",
    notes="Mean ± SE over two seeds. BF16 evaluation with FlashAttention-2.")

table(7, "Table 2", [
    {"benchmark":"Nemotron-CC","metric":"Validation cross-entropy","direction":"lower"},
    {"benchmark":"RULER-4K","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"RULER-8K","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"Extraction","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"TriviaQA","metric":"Exact match","unit":"%","direction":"higher","shots":"5"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"CS9","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"BF16/FP32 MP","protocol":"NoPE"}, "1.4210±0.0000 24.3±2.3 16.5±2.2 34.3±5.1 15.9±0.4 35.2±0.4 58.5±0.1"),
    ({"method":"Naive FP8 (Stale Delta)","protocol":"NoPE"}, "1.6572±0.0973 17.6±3.7 12.1±4.6 26.4±0.7 6.2±1.7 28.9±1.9 51.8±2.7"),
    ({"method":"Delta-Matching (ours)","protocol":"NoPE"}, "1.4216±0.0021 26.9±7.7 16.2±1.6 34.2±6.4 15.6±0.1 32.7±1.2 58.9±0.2"),
    ({"method":"BF16/FP32 MP","protocol":"No QK-norm"}, "1.4214±0.0012 58.5±1.9 46.5±5.2 65.7±0.0 16.1±0.3 35.0±0.7 59.1±0.2"),
    ({"method":"Delta-Matching (ours)","protocol":"No QK-norm"}, "1.4208±0.0014 60.5±0.6 50.3±0.4 64.7±0.9 15.9±0.0 34.5±1.4 58.9±0.5"),
    ({"method":"BF16/FP32 MP","protocol":"Head 256"}, "1.4135±0.0003 62.9±1.6 52.8±2.1 66.2±2.4 16.4±0.2 36.0±0.2 59.4±0.8"),
    ({"method":"Naive FP8 (Stale Delta)","protocol":"Head 256"}, "2.0709±0.0289 11.5±0.2 7.7±0.7 29.6±3.4 1.4±0.0 26.1±0.2 44.0±0.4"),
    ({"method":"Delta-Matching (ours)","protocol":"Head 256"}, "1.4146±0.0014 62.3±1.2 53.9±2.9 66.9±0.8 16.1±0.2 34.9±1.7 58.9±0.2"),
],
    model="GDN/GQA 1.67B",
    notes="Mean ± SE over two seeds. BF16 evaluation with FlashAttention-2.")

table(8, "Table 3", [
    {"benchmark":"Nemotron-CC","metric":"Validation cross-entropy","direction":"lower"},
    {"benchmark":"RULER-4K","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"RULER-8K","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"Extraction","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"TriviaQA","metric":"Exact match","unit":"%","direction":"higher","shots":"5"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"CS9","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"BF16/FP32 MP","model":"GDN/MLA 1.67B"}, "1.4178±0.0032 54.9±2.2 47.4±0.1 66.7±0.1 15.7±0.3 36.3±1.6 59.2±0.0"),
    ({"method":"Naive FP8 (Stale Delta)","model":"GDN/MLA 1.67B"}, "1.9268±0.0844 25.9±2.0 18.9±5.3 42.9±4.4 2.0±0.7 26.1±0.5 46.0±1.3"),
    ({"method":"Delta-Matching (ours)","model":"GDN/MLA 1.67B"}, "1.4181±0.0024 60.4±0.6 50.0±1.7 67.5±0.1 16.3±0.3 34.4±0.5 59.2±0.3"),
    ({"method":"BF16/FP32 MP","model":"KDA/GQA 1.67B"}, "1.3994±0.0004 65.6±0.5 50.0±2.3 67.9±0.4 17.7±0.1 34.8±0.1 60.2±0.3"),
    ({"method":"Naive FP8 (Stale Delta)","model":"KDA/GQA 1.67B"}, "1.8224±0.1100 26.2±10.9 22.9±9.2 44.2±11.2 3.4±1.0 26.2±0.3 48.5±2.2"),
    ({"method":"Delta-Matching (ours)","model":"KDA/GQA 1.67B"}, "1.3988±0.0001 60.7±2.4 50.7±2.2 66.8±1.3 18.3±0.2 35.7±1.9 60.0±0.1"),
],
    model="GDN/GQA 1.67B",
    notes="Mean ± SE over two seeds. BF16 evaluation with FlashAttention-2.")

table(8, "Table 4", [
    {"benchmark":"Nemotron-CC","metric":"Validation cross-entropy","direction":"lower"},
    {"benchmark":"RULER-4K","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"RULER-8K","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"Extraction","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"TriviaQA","metric":"Exact match","unit":"%","direction":"higher","shots":"5"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"CS9","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"BF16/FP32 MP","model":"GDN/GQA 0.569B"}, "1.5233±0.0005 45.4±0.5 37.8±0.4 65.6±0.6 10.2±0.4 28.9±0.5 54.7±0.1"),
    ({"method":"Naive FP8 (Stale Delta)","model":"GDN/GQA 0.569B"}, "1.5399±0.0144 48.7±1.2 40.6±1.1 62.3±0.9 9.6±0.6 28.5±1.3 53.8±0.6"),
    ({"method":"Delta-Matching (ours)","model":"GDN/GQA 0.569B"}, "1.5228±0.0015 46.3±1.0 38.2±0.8 62.9±0.2 9.9±0.3 28.7±1.8 54.6±0.0"),
    ({"method":"BF16/FP32 MP","model":"GDN/GQA 5.289B"}, "1.3349±0.0011 65.6±0.2 53.5±1.8 71.0±0.9 21.7±0.4 42.0±0.5 63.1±0.1"),
    ({"method":"Naive FP8 (Stale Delta)","model":"GDN/GQA 5.289B"}, "1.9327±0.0349 23.4±2.4 16.3±5.8 37.1±2.3 2.0±0.1 26.3±0.2 45.4±0.3"),
    ({"method":"Delta-Matching (ours)","model":"GDN/GQA 5.289B"}, "1.3374±0.0005 69.2±2.0 58.6±0.1 70.3±0.6 21.6±0.1 41.3±0.2 62.0±0.4"),
],
    model="GDN/GQA 1.67B",
    notes="Mean ± SE over two seeds. BF16 evaluation with FlashAttention-2.")

table(9, "Table 5", [
    {"benchmark":"RULER-4K","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"RULER-8K","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"RULER-16K","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"RULER-32K","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"RULER-64K","metric":"Recall","unit":"%","direction":"higher"},
    {"benchmark":"Extraction","metric":"Recall","unit":"%","direction":"higher"},
], [
    ({"method":"BF16/FP32 MP"}, "66.3±0.9 59.2±3.3 55.1±3.7 50.0±5.1 46.0±4.5 69.0±1.6"),
    ({"method":"cuDNN/TE FP8 (converged seed)"}, "67.1 57.3 54.5 48.1 40.3 68.7"),
    ({"method":"Naive FP8 (Stale Delta)"}, "62.8±1.7 56.2±1.5 50.0±2.2 45.8±0.8 40.1±0.6 64.5±0.4"),
    ({"method":"Delta-Matching (ours)"}, "67.6±4.4 62.2±2.8 55.4±1.1 51.6±0.1 45.6±0.6 67.9±0.6"),
],
    model="GDN/GQA 1.67B",
    protocol="8K to 64K context extension",
    notes="Mean ± SE over two seeds, except for cuDNN/TE with one divergent run.")

coverage("Tables 1–5 include aggregate and per-task results, attention and architecture variants, parameter scales and context extension. The divergent no-QK-norm run and divergent cuDNN/TE seed have no numerical scores.")
