# xHPVGmLXjd  Under review as a conference paper at ICLR 2025

table(9, "Table 1", [
    {"benchmark":"NarrativeQA"},
    {"benchmark":"Qasper"},
    {"benchmark":"MultiQA-en"},
    {"benchmark":"MultifQA-zh"},
    {"benchmark":"HotpotQA"},
    {"benchmark":"2WikiMultiQA"},
], [
    ({"method":"FP16 (baseline)","kv_bits":"16"}, "20.79 29.42 42.83 34.33 33.05 24.14"),
    ({"method":"KIVI","kv_bits":"3"}, "20.96 29.01 40.93 34.75 32.79 23.01"),
    ({"method":"QJL (ours)","kv_bits":"3"}, "20.67 28.48 40.94 29.71 35.62 23.60"),
    ({"method":"KVQuant","kv_bits":"4.3"}, "20.14 28.77 44.22 34.44 34.06 23.05"),
    ({"method":"QJL (ours)","kv_bits":"4.3"}, "20.72 30.02 41.18 31.73 34.22 22.63"),
    ({"method":"KIVI","kv_bits":"5"}, "20.49 28.90 43.24 34.66 33.07 24.86"),
    ({"method":"QJL (ours)","kv_bits":"5"}, "21.09 29.11 41.58 31.86 35.65 24.61"),
],
    model="longchat-7b-v1.5-32k",
    metric="F1",
    direction="higher",
    protocol="LongBench, maximum sequence length 31,500",
    notes="Bits per floating-point number in the cache.")

table(9, "Table 2", [
    {"benchmark":"Lambada-OpenAI","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MathQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FP16 (baseline)","kv_bits":"16","model":"Llama-2-7B"}, "73.90 57.18 78.07 28.11 41.85"),
    ({"method":"KIVI","kv_bits":"3","model":"Llama-2-7B"}, "73.88 57.13 78.07 28.11 41.81"),
    ({"method":"QJL (ours)","kv_bits":"3","model":"Llama-2-7B"}, "73.88 57.14 78.07 28.17 41.78"),
    ({"method":"BF16 (baseline)","kv_bits":"16","model":"Llama-3-8B"}, "75.59 60.17 79.65 40.64 62.09"),
    ({"method":"QJL (ours)","kv_bits":"3","model":"Llama-3-8B"}, "75.61 60.13 79.87 40.60 62.12"),
],
    evaluator="LM-eval")

coverage("Tables 1 and 2 include all long- and regular-context panels. Dataset header spellings and bits per FPN are preserved. Figure-only measurements and supplementary experiments remain outside this extraction.")
