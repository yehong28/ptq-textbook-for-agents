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

for name,shape,base,orig,sage,speedup in [
    ("CogvideoX","(2, 30, 17776, 64)","FlashAttn2","163.37","327.57","2.01"),
    ("Llama2","(4, 32, 1536, 128)","FlashAttn2","130.99","231.74","1.77"),
    ("UltraPixel","(2, 32, 7285, 64)","FlashAttn2","152.03","325.18","2.14"),
    ("Unidiffuser","(4, 24, 1105, 64)","xformers","105.68","246.93","2.34"),
    ("TIMM","(12, 64, 197, 64)","Torch","18.910","111.41","5.89")
]:
    setup=dict(benchmark="Attention",hardware="RTX4090",model=name,direction="higher",
               protocol="Q, K, V shape "+shape)
    table(9,"Table 7",[dict(metric="Attention speed")],[
        (dict(method=base),orig), (dict(method="SageAttention"),sage)
    ],notes="Table 7 omits the speed unit. The later ablation labels the same two SageAttention figures for CogvideoX and Llama2 in TOPS.",**setup)
    table(9,"Table 7",[dict(metric="Speedup",unit="x")],[
        (dict(method="SageAttention",notes="Relative to "+base),speedup)
    ],**setup)
coverage("Table 7 gives attention speeds on RTX4090. Table 8 covers all six end-to-end model panels. Section 5.1 supplies benchmark names. Kernel diagnostics, throughput plots, earlier design experiments and adaptive-quantization ablations remain outside these tables.")
