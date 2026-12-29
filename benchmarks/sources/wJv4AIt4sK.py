# Effective Interplay between Sparsity and Quantization: From Theory to Practice
cols = [dict(model=m, format=f) for m in ["OPT-125M","LLaMA-2-7B"]
        for f in ["FP32","INT8","MXFP8","MXFP6","HBFP8","HBFP6"]]
table(8, "Table 1", cols, [
    (dict(method="Dense", protocol="0% sparsity"), "27.65 28.06 28.45 28.01 27.81 29.91 5.12 5.15 5.17 5.16 5.12 5.24"),
    (dict(method="S→Q", protocol="50% sparsity"), "29.94 30.22 31.13 31.20 30.46 32.51 6.31 6.94 6.40 6.38 6.32 6.51"),
    (dict(method="Q→S", protocol="50% sparsity"), "- 34.71 36.39 35.60 37.48 40.86 - 8.13 8.47 9.32 9.86 10.20"),
    (dict(method="S→Q", protocol="2:4 sparsity"), "31.89 32.76 33.99 33.41 32.25 34.58 9.30 9.37 9.35 9.32 9.39 10.68"),
    (dict(method="Q→S", protocol="2:4 sparsity"), "- 45.06 44.16 42.25 46.57 55.64 - 14.65 14.35 14.50 14.98 18.64"),
], benchmark="WikiText2", metric="perplexity", direction="lower")
coverage("Table 1, both orders and sparsity patterns. Table 2 and figures excluded.")
