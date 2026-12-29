# MLakehNzt0  Under review as a conference paper at ICLR 2027

table(6, "Table 1", [
    {"method":"RAR-log"},
    {"method":"SmUni"},
    {"method":"SmRAR"},
    {"method":"SmRecalib"},
], [
    ({"model":"GPT-2"}, "65.0 84.8 89.2 –"),
    ({"model":"OPT-125M"}, "74.3 87.9 89.1 –"),
    ({"model":"TinyLlama-1.1B"}, "68.5 84.9 91.5 –"),
    ({"model":"Pythia-6.9B"}, "85.0 95.3 97.1 97.5"),
    ({"model":"Qwen2.5-7B"}, "96.2 90.5 99.4 99.4"),
    ({"model":"Qwen2.5-7B-Instruct"}, "95.5 89.6 98.9 98.9"),
    ({"model":"Mistral-7B"}, "−38.7 75.3 90.7 91.1"),
    ({"model":"OLMo-2-7B"}, "75.5 90.6 96.8 97.1"),
    ({"model":"Small-to-1B (9)"}, "69.3 85.9 90.0 –"),
    ({"model":"Matched 7B (15)"}, "62.7 88.3 96.6 96.8"),
    ({"model":"All (24)"}, "65.2 87.4 94.1 –"),
],
    benchmark="WikiText-2, C4 and FineWeb-Edu",
    metric="Mean LM degradation reduction vs. uniform 6-bit",
    direction="higher",
    unit="%",
    protocol="6-bit activation budget")

table(7, "Table 2", [
    {"method":"Clean"},
    {"method":"Uniform","protocol":"6-bit activation budget"},
    {"method":"SmUni","protocol":"6-bit activation budget"},
    {"method":"SmRAR","protocol":"6-bit activation budget"},
    {"method":"SmTask","protocol":"6-bit activation budget"},
], [
    ({"model":"Qwen2.5-7B"}, "57.6 28.4 53.7 56.7 57.1"),
    ({"model":"Qwen2.5-7B-Instruct"}, "58.6 29.1 52.4 59.0 58.2"),
    ({"model":"Mistral-7B"}, "60.4 57.9 59.4 59.3 59.6"),
    ({"model":"OLMo-2-7B"}, "61.9 51.1 60.7 60.7 60.9"),
    ({"model":"Four-model mean"}, "59.6 41.6 56.6 58.9 58.9"),
],
    benchmark="ARC-Easy, ARC-Challenge, OpenBookQA and WinoGrande",
    metric="Average accuracy",
    unit="%",
    direction="higher",
    shots="0",
    evaluator="lm-evaluation-harness",
    split="Full datasets")

coverage("Tables 1 and 2 include corpus and task aggregates, control policies and all checkpoint rows. Figures, per-dataset appendix scores and packing studies are excluded.")
