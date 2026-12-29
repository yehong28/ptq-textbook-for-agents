# OL44KtasKc  Published as a conference paper at ICLR 2025

table(10, "Table 8", [
    {"benchmark":"WikiText","metric":"Perplexity","direction":"lower"},
    {"benchmark":"LAMBADA","metric":"Accuracy","direction":"higher"},
    {"benchmark":"MMLU","metric":"Accuracy","direction":"higher"},
], [
    ({"method":"Full-Precision"}, "5.823 0.886 0.46"),
    ({"method":"SageAttention"}, "5.824 0.887 0.46"),
],
    model="Llama2 (7B)",
    shots="0",
    notes="The table abbreviates LAMBADA as Lambda. Accuracy is on the printed fractional scale.")

table(10, "Table 8", [
    {"metric":"CLIPSIM","direction":"higher"},
    {"metric":"CLIP-T","direction":"higher"},
    {"metric":"VQA-a","direction":"higher"},
    {"metric":"VQA-t","direction":"higher"},
    {"metric":"FScore","direction":"higher"},
], [
    ({"method":"Full-Precision"}, "0.1837 0.9976 68.962 75.925 3.7684"),
    ({"method":"SageAttention"}, "0.1836 0.9976 68.839 75.037 3.8339"),
],
    model="CogvideoX",
    benchmark="open-sora prompts")

table(10, "Table 8", [
    {"metric":"FID","direction":"lower"},
    {"metric":"sFID","direction":"lower"},
    {"metric":"CLIP","direction":"higher"},
    {"metric":"IR","direction":"higher"},
], [
    ({"model":"Unidiffuser","method":"Full-Precision"}, "163.33 145.08 0.3152 0.1609"),
    ({"model":"Unidiffuser","method":"SageAttention"}, "166.49 143.18 0.3154 0.1521"),
    ({"model":"UltraPixel","method":"Full-Precision"}, "179.78 141.35 0.3132 0.6169"),
    ({"model":"UltraPixel","method":"SageAttention"}, "179.79 141.63 0.3131 0.6110"),
],
    benchmark="COCO annotations")

table(10, "Table 8", [
    {"benchmark":"ImageNet","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ImageNet-Sketch","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ImageNet-Rendition","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Full-Precision"}, "84.79 45.32 59.55"),
    ({"method":"SageAttention"}, "84.74 45.78 60.32"),
],
    model="TIMM")

table(10, "Table 8", [
    {"benchmark":"TextVQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"POPE","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"VQAv2","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Full-Precision"}, "60.25 86.45 77.55"),
    ({"method":"SageAttention"}, "60.09 86.44 77.47"),
],
    model="Llava1.6")

coverage("Table 8 covers all six end-to-end model panels. Section 5.1 supplies benchmark names. Kernel diagnostics, throughput, earlier design experiments and adaptive-quantization ablations are omitted.")
