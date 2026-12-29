# Compressing Large Language Models by Joint Sparsification and Quantization
wiki = dict(benchmark="WikiText2", metric="perplexity", direction="lower")
profile = [
    dict(benchmark="Theoretical compute", metric="MACs", unit="T", direction="lower"),
    dict(benchmark="Theoretical storage", metric="model size", unit="G", direction="lower"),
    wiki,
]
names = "PIQA BoolQ MMLU HellaSwag Arc-e Arc-c WinoGrande".split()
tasks = [dict(benchmark=b, metric="accuracy", shots="0", direction="higher") for b in names]
tasks.append(dict(benchmark=", ".join(names), metric="average accuracy", shots="0", direction="higher"))
table(6, "Table 1", profile+tasks, [
    (dict(model="LLaMA-7B", method="Original"), "14.64 12.6 9.42 79.16 74.95 33.0 76.20 72.81 44.71 70.01 64.41"),
    (dict(model="LLaMA-7B", method="Wanda"), "3.24 1.8 260364.00 50.98 48.41 22.9 26.46 26.85 26.88 50.28 36.11"),
    (dict(model="LLaMA-7B", method="LLM-Pruner"), "3.24 1.8 2535837.61 49.35 46.91 23.5 26.26 26.77 28.92 49.96 35.95"),
    (dict(model="LLaMA-7B", method="SparseGPT"), "3.24 1.8 5789.33 51.41 37.98 23.2 27.15 26.01 25.09 48.70 34.22"),
    (dict(model="LLaMA-7B", method="SmoothQuant"), "3.24 4.7 12.70 76.93 72.60 28.4 71.56 70.16 41.72 66.06 61.06"),
    (dict(model="LLaMA-7B", method="OmniQuant"), "3.24 4.7 12.49 77.24 73.27 28.5 71.33 69.10 42.11 68.10 61.38"),
    (dict(model="LLaMA-7B", method="Wanda+SmoothQuant"), "3.24 3.5 12.34 77.97 72.69 28.1 71.84 68.27 41.89 68.43 61.31"),
    (dict(model="LLaMA-7B", method="SparseGPT+SmoothQuant"), "3.24 3.5 11.98 77.20 73.24 30.2 70.91 68.48 41.21 69.30 61.51"),
    (dict(model="LLaMA-7B", method="JSQ"), "3.24 3.5 11.04 78.72 74.58 30.0 72.33 69.30 43.42 69.58 62.56"),
    (dict(model="LLaMA-13B", method="Original"), "26.52 24.3 8.21 80.14 77.89 42.1 79.09 74.75 47.70 72.77 67.78"),
    (dict(model="LLaMA-13B", method="Wanda"), "4.09 3.4 172946.83 50.33 37.83 25.7 26.47 26.81 26.54 49.49 34.74"),
    (dict(model="LLaMA-13B", method="LLM-Pruner"), "4.09 3.4 934523.91 49.67 38.10 25.0 25.52 25.97 29.10 49.96 34.76"),
    (dict(model="LLaMA-13B", method="SparseGPT"), "4.09 3.4 1265.67 51.36 38.07 23.2 28.02 27.82 23.46 49.72 34.52"),
    (dict(model="LLaMA-13B", method="SmoothQuant"), "4.09 9.1 11.65 77.80 70.98 31.9 76.97 68.52 41.72 69.61 62.50"),
    (dict(model="LLaMA-13B", method="OmniQuant"), "4.09 9.1 10.27 78.80 75.43 36.4 75.31 70.11 43.63 70.32 64.29"),
    (dict(model="LLaMA-13B", method="Wanda+SmoothQuant"), "4.09 6.8 10.39 78.45 75.66 31.5 75.54 71.21 44.71 69.61 63.81"),
    (dict(model="LLaMA-13B", method="SparseGPT+SmoothQuant"), "4.09 6.8 10.49 78.40 76.61 32.8 75.45 69.53 44.11 67.96 63.55"),
    (dict(model="LLaMA-13B", method="JSQ"), "4.09 6.8 9.58 80.05 78.16 38.2 75.41 72.93 46.67 72.24 66.24"),
    (dict(model="LLaMA-33B", method="Original"), "33.12 60.6 6.24 82.21 82.72 54.4 82.62 78.91 52.90 75.77 72.79"),
    (dict(model="LLaMA-33B", method="Wanda"), "4.77 8.5 313764.56 50.00 42.78 22.8 26.20 26.56 27.39 49.64 35.05"),
    (dict(model="LLaMA-33B", method="LLM-Pruner"), "4.77 8.5 3533383.20 48.97 39.63 24.2 25.94 26.18 26.96 49.01 34.41"),
    (dict(model="LLaMA-33B", method="SparseGPT"), "4.77 8.5 461.82 52.34 57.25 22.9 29.10 28.70 22.18 47.99 37.21"),
    (dict(model="LLaMA-33B", method="SmoothQuant"), "4.77 22.7 11.05 77.04 76.24 36.8 76.86 72.56 50.17 72.45 66.02"),
    (dict(model="LLaMA-33B", method="OmniQuant"), "4.77 22.7 9.41 79.05 78.20 45.1 78.54 73.37 50.82 75.22 68.61"),
    (dict(model="LLaMA-33B", method="Wanda+SmoothQuant"), "4.77 17.0 8.00 77.97 80.98 38.2 79.35 74.71 51.11 74.19 68.07"),
    (dict(model="LLaMA-33B", method="SparseGPT+SmoothQuant"), "4.77 17.0 8.05 77.75 82.78 43.7 79.20 74.37 50.43 74.66 68.98"),
    (dict(model="LLaMA-33B", method="JSQ"), "4.77 17.0 7.68 79.20 81.92 49.3 80.76 76.35 51.92 77.51 70.27"),
    (dict(model="LLaMA2-7B", method="Original"), "14.64 12.6 8.79 79.11 77.71 41.6 76.01 74.49 46.25 69.06 66.32"),
    (dict(model="LLaMA2-7B", method="Wanda"), "3.24 1.8 100584.54 48.97 37.83 25.5 26.31 26.26 26.96 49.96 34.54"),
    (dict(model="LLaMA2-7B", method="SmoothQuant"), "3.24 4.7 12.22 76.12 72.32 35.2 72.86 70.63 43.69 64.56 62.20"),
    (dict(model="LLaMA2-7B", method="Wanda+SmoothQuant"), "3.24 3.5 10.74 78.35 75.44 34.2 72.91 69.53 43.17 67.17 62.97"),
    (dict(model="LLaMA2-7B", method="JSQ"), "3.24 3.5 10.64 79.09 76.10 34.6 73.28 71.23 45.56 69.03 64.13"),
    (dict(model="LLaMA2-13B", method="Original"), "26.52 24.3 7.90 80.52 80.61 52.1 79.37 77.48 49.06 72.30 70.21"),
    (dict(model="LLaMA2-13B", method="Wanda"), "4.09 3.4 201702.58 49.29 37.83 22.9 25.81 27.06 26.79 51.70 34.48"),
    (dict(model="LLaMA2-13B", method="SmoothQuant"), "4.09 9.1 9.32 77.97 76.42 46.4 75.85 73.78 45.14 67.64 66.17"),
    (dict(model="LLaMA2-13B", method="Wanda+SmoothQuant"), "4.09 6.8 9.79 78.54 78.91 46.7 76.64 73.23 47.61 70.09 67.38"),
    (dict(model="LLaMA2-13B", method="JSQ"), "4.09 6.8 8.58 79.25 79.61 48.5 76.32 75.51 46.25 71.84 68.18"),
    (dict(model="ChatGLM3-6B", method="Original"), "12.24 11.6 10.12 81.45 86.45 62.1 78.01 79.59 53.58 72.61 73.40"),
    (dict(model="ChatGLM3-6B", method="Wanda"), "2.20 1.6 49249.03 51.58 49.20 23.0 26.18 25.00 25.94 49.33 35.75"),
    (dict(model="ChatGLM3-6B", method="SmoothQuant"), "2.20 4.4 15.23 73.12 75.54 48.7 51.30 60.82 36.60 53.83 57.13"),
    (dict(model="ChatGLM3-6B", method="Wanda+SmoothQuant"), "2.20 3.3 12.01 78.67 83.43 57.7 72.42 73.86 46.59 68.35 68.72"),
    (dict(model="ChatGLM3-6B", method="JSQ"), "2.20 3.3 11.83 79.89 83.89 57.9 73.34 75.10 47.02 69.74 69.55"),
])
table(6, "Table 2", profile, [
    (dict(method="Original", model="LLaMA-7B"), "14.64 12.6 9.42"),
    (dict(method="Unstructured", model="LLaMA-7B"), "3.03 3.2 11.45"),
    (dict(method="Structured 2:4", model="LLaMA-7B"), "3.03 3.2 13.54"),
    (dict(method="Structured 4:8", model="LLaMA-7B"), "3.03 3.2 12.15"),
    (dict(method="Original", model="LLaMA2-7B"), "14.64 12.6 8.79"),
    (dict(method="Unstructured", model="LLaMA2-7B"), "3.03 3.2 10.89"),
    (dict(method="Structured 2:4", model="LLaMA2-7B"), "3.03 3.2 13.24"),
    (dict(method="Structured 4:8", model="LLaMA2-7B"), "3.03 3.2 12.07"),
])
table(6, "Table 3", profile, [
    (dict(method="JSQ"), "3.24 3.5 11.04"),
    (dict(method="-SAR"), "3.24 3.5 11.75"),
    (dict(method="-Editing"), "3.24 3.5 11.62"),
    (dict(method="-Search"), "3.24 3.5 11.29"),
], model="LLaMA-7B")
table(7, "Table 4", profile, [
    (dict(method="JSQ"), "3.24 3.5 11.04"),
    (dict(method="JSQ (GPTQ)"), "3.24 3.5 11.06"),
], model="LLaMA-7B")
table(7, "Table 5", profile, [
    (dict(method="Original"), "14.64 12.6 9.42"),
    (dict(method="JSQ"), "3.24 3.5 11.04"),
    (dict(method="JSQ (finetune)"), "3.24 3.5 10.30"),
], model="LLaMA-7B")
ablation = dict(method="JSQ", model="LLaMA-7B", **wiki)
table(7, "Table 6", [dict(protocol="λ="+s) for s in "12345"], [({}, "11.15 11.04 14.22 147.83 136.64")], **ablation)
table(8, "Table 8", [dict(calibration=s+" samples") for s in ["8","16","32","64","128"]],
      [({}, "11.14 11.13 11.06 11.05 11.04")], **ablation)
coverage("Tables 1–6 and 8 contain all main-body numeric results. Table 7 gives qualitative generations. Section 4 identifies WikiText2, describes MACs and sizes as theoretical and uses LLaMA-7B for ablations. The matched compute budgets do not uniquely specify weight widths. Plots and appendices excluded.")
