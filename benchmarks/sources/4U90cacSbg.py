# 4U90cacSbg  Under review as a conference paper at ICLR 2027

table(8, "Table 1", [
    {"metric":"Model size","direction":"lower","unit":"MiB"},
    {"metric":"PSNR float","direction":"higher","unit":"dB"},
    {"metric":"Fallbacks","direction":"lower"},
    {"metric":"Final-test violations","direction":"lower"},
], [
    ({"format":"Uniform","method":"Greedy"}, "27.716 29.329 7 1"),
    ({"format":"Companded","method":"Greedy"}, "17.904 29.050 8 3"),
    ({"format":"Uniform","method":"Local mean"}, "15.680 29.090 3 2"),
    ({"format":"Companded","method":"Local mean"}, "16.856 29.070 6 3"),
],
    model="3D Gaussian Splatting",
    benchmark="Eight-scene matched codec–policy ablation",
    protocol="Three training seeds, 24 runs per row",
    evaluator="Historical evaluator for PSNR float")

coverage("Table 1 includes the four matched codec and policy ablations. The second table and plotted scene and domain comparisons are omitted.")
