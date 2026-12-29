# Q472 | Soft Prompt Recovers Compressed LLMs, Transferably

table(
    7, "Table 1",
    [
        {},
    ],
    [
        ({"model": "LLaMA-2-13B","format": "fp16","method": "No recovery"}, "6.96"),
        ({"model": "LLaMA-2-13B","format": "3bit","method": "No recovery"}, "9.24"),
        ({"model": "LLaMA-2-13B","format": "3bit","method": "Soft Prompt"}, "6.75"),
        ({"model": "LLaMA-2-13B","format": "3bit","method": "LoRA"}, "8.15"),
        ({"model": "BLOOM-7B","format": "fp16","method": "No recovery"}, "15.87"),
        ({"model": "BLOOM-7B","format": "3bit","method": "No recovery"}, "18.40"),
        ({"model": "BLOOM-7B","format": "3bit","method": "Soft Prompt"}, "13.54"),
        ({"model": "BLOOM-7B","format": "3bit","method": "LoRA"}, "17.26"),
    ],
    benchmark="C4",
    metric="Perplexity",
    direction="lower",
    split="validation",
)

table(
    8, "Table 3",
    [
        {},
    ],
    [
        ({"model": "LLaMA-2-13B","format": "fp16","method": "No recovery"}, "5.58"),
        ({"model": "LLaMA-2-13B","format": "3bit","method": "No recovery"}, "7.88"),
        ({"model": "LLaMA-2-13B","format": "3bit","method": "Soft Prompt"}, "5.89"),
        ({"model": "LLaMA-2-13B","format": "3bit","method": "LoRA"}, "7.07"),
        ({"model": "BLOOM-7B","format": "fp16","method": "No recovery"}, "13.26"),
        ({"model": "BLOOM-7B","format": "3bit","method": "No recovery"}, "16.06"),
        ({"model": "BLOOM-7B","format": "3bit","method": "Soft Prompt"}, "12.42"),
        ({"model": "BLOOM-7B","format": "3bit","method": "LoRA"}, "15.65"),
    ],
    benchmark="Wikitext2",
    metric="Perplexity",
    direction="lower",
    shots="0",
    split="test",
)

table(
    7, "Table 2",
    [
        {"benchmark": "PTB"},
        {"benchmark": "Wikitext2"},
    ],
    [
        ({"method": "Full"}, "11.02 6.33"),
        ({"method": "Full, direct prompt"}, "6.86 5.57"),
        ({"method": "w./o. prompt","format": "4-bit"}, "11.65 6.92"),
        ({"method": "w./ direct prompt","format": "4-bit"}, "7.04 5.88"),
        ({"method": "w./ transferred prompt","format": "4-bit"}, "9.25 6.26"),
        ({"method": "w./o. prompt","format": "3-bit"}, "15.74 9.45"),
        ({"method": "w./ direct prompt","format": "3-bit"}, "7.76 6.33"),
        ({"method": "w./ transferred prompt","format": "3-bit"}, "10.81 6.90"),
        ({"method": "w./o. prompt","format": "2-bit"}, "5883.13 2692.81"),
        ({"method": "w./ direct prompt","format": "2-bit"}, "14.98 16.67"),
        ({"method": "w./ transferred prompt","format": "2-bit"}, "29.82 20.56"),
    ],
    metric="Perplexity",
    direction="lower",
    split="test",
    model="LLaMA-7B",
)

table(
    8, "Table 4",
    [
        {"benchmark": "C4","metric": "Perplexity","direction": "lower","split": "validation"},
        {"benchmark": "Wikitext-2","metric": "Perplexity","direction": "lower","split": "test"},
        {"benchmark": "PTB","metric": "Perplexity","direction": "lower","split": "test"},
    ],
    [
        ({"method": "Full"}, "7.59 6.34 11.02"),
        ({"method": "50% + 4-bit (w./o. prompt)"}, "10.94 9.67 17.39"),
        ({"method": "50% + 4-bit (w./ prompt)"}, "7.38 7.31 10.64"),
    ],
    model="LLaMA-7B",
)

coverage("Extracted Table 1 (p. 7), Table 3 (p. 8), Table 2 (p. 7), Table 4 (p. 8). Recovery, transfer and joint compression results. The model family and prompt choice remain separate from trainable parameter counts. Other tables, figures and appendix results remain outside this extraction.")
