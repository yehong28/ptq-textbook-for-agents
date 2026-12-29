# Q189  FAFO: Lossy KV Cache Compression for Lossless Inference Acceleration via Draftless Fumble Decoding

table(8, "Table 2", [
    {"benchmark":"MT-bench","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"MT-bench","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"GSM8K","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"HumanEval-Completion","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"HumanEval-Completion","metric":"Average acceptance length","direction":"higher"},
], [
    ({"method":"FAFO-Stream"}, "1.91 2.29 1.63 2.70 2.03 2.34"),
    ({"method":"FAFO-Quest"}, "1.32 2.20 1.40 2.60 1.63 2.33"),
    ({"method":"Lookahead"}, "1.61 1.66 1.58 1.65 1.72 1.77"),
    ({"method":"TriForce"}, "0.21 1.06 0.17 1.12 0.22 1.06"),
    ({"method":"SWIFT"}, "1.17 2.65 1.22 2.43 1.13 3.79"),
],
    model="Llama-2-7b-chat")

table(8, "Table 2", [
    {"benchmark":"MT-bench","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"MT-bench","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"GSM8K","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"HumanEval-Completion","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"HumanEval-Completion","metric":"Average acceptance length","direction":"higher"},
], [
    ({"method":"FAFO-Stream"}, "1.58 2.12 1.60 2.10 1.65 2.00"),
    ({"method":"FAFO-Quest"}, "1.50 2.05 1.45 2.05 1.43 2.00"),
    ({"method":"Lookahead"}, "1.49 2.01 1.39 1.99 1.52 1.90"),
    ({"method":"SWIFT"}, "1.18 3.33 1.34 3.73 1.22 3.90"),
],
    model="Llama-3-8B-Instruct")

table(8, "Table 2", [
    {"benchmark":"MT-bench","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"MT-bench","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"GSM8K","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"HumanEval-Completion","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"HumanEval-Completion","metric":"Average acceptance length","direction":"higher"},
], [
    ({"method":"FAFO-Stream"}, "1.50 2.10 1.31 2.08 1.57 2.20"),
    ({"method":"FAFO-Quest"}, "1.40 2.08 1.28 2.08 1.48 2.19"),
    ({"method":"Lookahead"}, "1.21 2.01 1.25 2.01 1.28 2.10"),
    ({"method":"SWIFT"}, "0.94 2.93 0.98 3.22 1.03 2.38"),
],
    model="Llama-3.1-8B-Instruct")

table(8, "Table 2", [
    {"benchmark":"MT-bench","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"MT-bench","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"GSM8K","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"HumanEval-Completion","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"HumanEval-Completion","metric":"Average acceptance length","direction":"higher"},
], [
    ({"method":"FAFO-Stream"}, "1.43 2.10 1.60 2.30 1.44 2.10"),
    ({"method":"FAFO-Quest"}, "1.46 2.20 1.44 2.20 1.38 2.08"),
],
    model="Qwen2.5-7B-Instruct")

table(8, "Table 2", [
    {"benchmark":"MT-bench","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"MT-bench","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"GSM8K","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"HumanEval-Completion","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"HumanEval-Completion","metric":"Average acceptance length","direction":"higher"},
], [
    ({"method":"FAFO-Stream"}, "1.20 2.07 1.30 2.36 1.40 2.33"),
    ({"method":"Lookahead"}, "1.09 2.15 1.44 2.42 1.26 2.36"),
],
    model="Qwen2.5-32B-Instruct")

table(9, "Table 3", [
    {"benchmark":"Multi-News","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"Multi-News","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"LCC","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"LCC","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"TREC","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"TREC","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"Qasper","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"Qasper","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"2WikiMQA","metric":"Speedup","direction":"higher","unit":"×"},
    {"benchmark":"2WikiMQA","metric":"Average acceptance length","direction":"higher"},
], [
    ({"method":"FAFO-Stream"}, "1.97 2.81 1.78 3.08 2.01 4.27 2.20 3.54 1.94 3.73"),
    ({"method":"FAFO-Quest"}, "1.62 2.83 1.70 3.10 1.80 4.37 2.12 3.65 1.87 3.95"),
    ({"method":"Lookahead"}, "1.12 1.93 1.48 2.58 1.54 3.69 0.85 2.19 1.01 2.94"),
    ({"method":"SWIFT"}, "1.09 3.15 1.08 3.72 1.09 4.17 1.41 4.10 1.13 3.25"),
],
    model="L3.1 8B")

coverage("Tables 2 and 3 include every model, method, speedup and acceptance length. Introductory and appendix comparisons remain outside this extraction.")
