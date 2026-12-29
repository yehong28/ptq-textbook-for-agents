# MHFRiNs87o  Under review as a conference paper at ICLR 2027

table(8, "Table 1", [
    {"benchmark":"VBench","metric":"Total score","direction":"higher"},
    {"benchmark":"VBench-2.0","metric":"Total score","direction":"higher"},
    {"hardware":"RTX 5090","benchmark":"Video generation","metric":"Latency","direction":"lower","unit":"s"},
    {"hardware":"H100","benchmark":"Video generation","metric":"Latency","direction":"lower","unit":"s"},
], [
    ({"model":"Wan2.1-T2V-1.3B","method":"Full","format":"BF16","protocol":"480×832, 81 frames, 0% sparsity"}, "83.21 56.02 182 92"),
    ({"model":"Wan2.1-T2V-1.3B","method":"FastWan (VSA)","protocol":"480×832, 81 frames, 90% sparsity"}, "82.37 54.63 2.8 1.2"),
    ({"model":"Wan2.1-T2V-1.3B","method":"TurboDiffusion","protocol":"480×832, 81 frames, 90% sparsity"}, "82.52 54.61 2.0 1.0"),
    ({"model":"Wan2.1-T2V-1.3B","method":"SparkDiffusion (Ours)","format":"FP8","weight_bits":"8","activation_bits":"8","protocol":"480×832, 81 frames, 90% sparsity"}, "82.64 55.85 1.3 0.6"),
    ({"model":"Wan2.1-T2V-14B","method":"Full","format":"BF16","protocol":"720×1280, 81 frames, 0% sparsity"}, "83.69 60.20 4769 1757"),
    ({"model":"Wan2.1-T2V-14B","method":"FastWan (VSA)","protocol":"720×1280, 81 frames, 90% sparsity"}, "82.72 58.04 54.1 20.5"),
    ({"model":"Wan2.1-T2V-14B","method":"TurboDiffusion","protocol":"720×1280, 81 frames, 90% sparsity"}, "82.88 57.98 25.3 16.0"),
    ({"model":"Wan2.1-T2V-14B","method":"SparkDiffusion (Ours)","format":"FP8","weight_bits":"8","activation_bits":"8","protocol":"720×1280, 81 frames, 90% sparsity"}, "83.42 59.36 23.7 10.5"),
    ({"model":"Wan2.1-T2V-14B","method":"SparkDiffusion (Ours)","format":"FP8","weight_bits":"8","activation_bits":"8","protocol":"720×1280, 81 frames, 97% sparsity"}, "83.15 58.05 18.0 8.0"),
    ({"model":"Wan2.2-T2V-A14B","method":"Full","format":"BF16","protocol":"720×1280, 81 frames, 0% sparsity"}, "84.21 60.36 4545 1508"),
    ({"model":"Wan2.2-T2V-A14B","method":"SparkDiffusion (Ours)","format":"FP8","weight_bits":"8","activation_bits":"8","protocol":"720×1280, 81 frames, 90% sparsity"}, "83.75 59.77 32.4 10.5"),
    ({"model":"Wan2.2-T2V-A14B","method":"SparkDiffusion (Ours)","format":"FP8","weight_bits":"8","activation_bits":"8","protocol":"720×1280, 81 frames, 97% sparsity"}, "83.36 58.46 25.1 8"),
],
    notes="Latency excludes text encoding and VAE decoding.")

table(9, "Table 2", [
    {"benchmark":"V-JEPA 2","metric":"Pairwise cosine distance","direction":"higher"},
    {"benchmark":"V-JEPA 2","metric":"Pairwise ℓ2 distance","direction":"higher"},
    {"benchmark":"VideoMAE V2","metric":"Pairwise cosine distance","direction":"higher"},
    {"benchmark":"VideoMAE V2","metric":"Pairwise ℓ2 distance","direction":"higher"},
], [
    ({"method":"Full Attention","protocol":"0% sparsity","format":"BF16"}, "0.125 27.15 0.0252 2.83"),
    ({"method":"FastWan (VSA)","protocol":"90% sparsity"}, "0.075 21.31 0.0117 2.05"),
    ({"method":"TurboDiffusion","protocol":"90% sparsity"}, "0.078 21.67 0.0125 2.21"),
    ({"method":"SparkDiffusion (Ours)","protocol":"97% sparsity","format":"FP8","weight_bits":"8","activation_bits":"8"}, "0.087 23.04 0.0142 2.47"),
],
    model="Wan2.1-T2V-14B-720P",
    notes="Five videos per prompt, five noise seeds and 1000 prompts.")

coverage("Tables 1 and 2 include both aggregate quality scores, both hardware latencies and the diversity matrix. Capability subcategories and the objective ablation are excluded.")
