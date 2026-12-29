# Q406  Memory-Efficient Visual Autoregressive Modeling with Scale-Aware KV Cache Compression

table(7, "Table 1", [
    {"model":"Infinity-2B","metric":"KV cache","direction":"lower","unit":"MB"},
    {"model":"Infinity-2B","metric":"FID","direction":"lower"},
    {"model":"Infinity-2B","metric":"LPIPS","direction":"lower"},
    {"model":"Infinity-2B","metric":"PSNR","direction":"higher"},
    {"model":"Infinity-8B","metric":"KV cache","direction":"lower","unit":"MB"},
    {"model":"Infinity-8B","metric":"FID","direction":"lower"},
    {"model":"Infinity-8B","metric":"LPIPS","direction":"lower"},
    {"model":"Infinity-8B","metric":"PSNR","direction":"higher"},
], [
    ({"method":"Full Cache","protocol":"Budget 100%"}, "38550 - - - 84328 - - -"),
    ({"method":"Sliding Window","protocol":"Budget 20%"}, "7800 5.63 0.17 20.71 17062 4.82 0.14 20.99"),
    ({"method":"StreamingLLM","protocol":"Budget 20%"}, "7800 3.85 0.12 22.00 17062 3.94 0.14 21.65"),
    ({"method":"SnapKV","protocol":"Budget 20%"}, "7800 3.25 0.12 22.51 17062 3.10 0.10 22.65"),
    ({"method":"PyramidKV","protocol":"Budget 20%"}, "7800 3.23 0.11 22.62 17062 3.03 0.10 22.76"),
    ({"method":"ScaleKV","protocol":"Budget 20%"}, "7800 1.82 0.08 24.84 17062 1.45 0.06 25.60"),
    ({"method":"Sliding Window","protocol":"Budget 10%"}, "3900 8.58 0.24 18.99 8531 8.71 0.20 19.02"),
    ({"method":"StreamingLLM","protocol":"Budget 10%"}, "3900 5.49 0.19 19.79 8531 6.29 0.17 19.97"),
    ({"method":"SnapKV","protocol":"Budget 10%"}, "3900 4.66 0.16 20.83 8531 4.68 0.15 20.60"),
    ({"method":"PyramidKV","protocol":"Budget 10%"}, "3900 4.52 0.16 20.92 8531 4.69 0.14 20.79"),
    ({"method":"ScaleKV","protocol":"Budget 10%"}, "3900 2.53 0.11 22.64 8531 2.12 0.09 23.25"),
    ({"method":"Sliding Window","protocol":"Budget 4%"}, "1590 16.68 0.30 17.49 3478 19.23 0.27 17.50"),
    ({"method":"StreamingLLM","protocol":"Budget 4%"}, "1590 8.71 0.25 18.31 3478 8.54 0.22 18.63"),
    ({"method":"SnapKV","protocol":"Budget 4%"}, "1590 5.10 0.24 18.23 3478 6.68 0.19 19.15"),
    ({"method":"PyramidKV","protocol":"Budget 4%"}, "1590 5.51 0.23 18.65 3478 6.55 0.19 19.26"),
    ({"method":"ScaleKV","protocol":"Budget 4%"}, "1590 3.51 0.16 20.82 3478 3.37 0.12 21.41"),
],
    benchmark="MS-COCO 2017",
    notes="Output consistency against the full cache.")

table(7, "Table 2", [
    {"benchmark":"GenEval","metric":"Two Obj."},
    {"benchmark":"GenEval","metric":"Position"},
    {"benchmark":"GenEval","metric":"Color Attri."},
    {"benchmark":"GenEval","metric":"Overall"},
    {"benchmark":"DPG","metric":"Global"},
    {"benchmark":"DPG","metric":"Relation"},
    {"benchmark":"DPG","metric":"Overall"},
], [
    ({"model":"SDXL","method":"SDXL"}, "0.74 0.15 0.23 0.55 83.27 86.76 74.65"),
    ({"model":"LlamaGen","method":"LlamaGen"}, "0.34 0.07 0.04 0.32 - - 65.16"),
    ({"model":"Show-o","method":"Show-o"}, "0.80 0.31 0.50 0.68 - - 67.48"),
    ({"model":"PixArt-Sigma","method":"PixArt-Sigma"}, "0.62 0.14 0.27 0.55 86.89 86.59 80.54"),
    ({"model":"HART","method":"HART"}, "0.62 0.13 0.18 0.51 - - 80.89"),
    ({"model":"DALL-E 3","method":"DALL-E 3"}, "- - - 0.67 90.97 90.58 83.50"),
    ({"model":"Emu3","method":"Emu3"}, "0.81 0.49 0.45 0.66 - - 81.60"),
    ({"model":"Infinity-2B","method":"Infinity-2B"}, "0.84 0.43 0.57 0.725 89.01 90.03 83.06"),
    ({"model":"Infinity-2B","method":"+ ScaleKV (10%)"}, "0.84 0.44 0.55 0.730 82.45 90.48 83.01"),
    ({"model":"Infinity-8B","method":"Infinity-8B"}, "0.89 0.61 0.68 0.792 89.51 93.08 86.61"),
    ({"model":"Infinity-8B","method":"+ ScaleKV (10%)"}, "0.89 0.61 0.67 0.790 92.49 88.92 86.49"),
],
    direction="higher")

table(9, "Table 3", [
    {"metric":"Running memory","direction":"lower","unit":"GB"},
    {"metric":"KV cache memory","direction":"lower","unit":"GB"},
    {"metric":"Params memory","direction":"lower","unit":"GB"},
    {"metric":"Total memory","direction":"lower","unit":"GB"},
], [
    ({"method":"Infinity","protocol":"Infinity (bs=1)"}, "1.1 10.5 19.5 31.4"),
    ({"method":"ScaleKV (10%)","protocol":"Infinity (bs=1)"}, "0.8 1.1 19.5 21.4"),
    ({"method":"Infinity","protocol":"Infinity (bs=8)","notes":"OOM (>100GB) in total memory."}, "- 85 19.5 OOM"),
    ({"method":"ScaleKV (10%)","protocol":"Infinity (bs=8)"}, "21.1 8.5 19.5 49.2"),
    ({"method":"Infinity","protocol":"Infinity (bs=16)","notes":"OOM (>100GB) in total memory."}, "- 170 19.5 OOM"),
    ({"method":"ScaleKV (10%)","protocol":"Infinity (bs=16)"}, "42.4 17.1 19.5 78.8"),
],
    benchmark="Batch size memory comparison",
    model="Infinity")

coverage("Tables 1–3 include output consistency, perceptual scores and batch-size memory consumption. The memory table labels the model Infinity without a size. OOM cells retain the threshold in notes. Figures are excluded.")
