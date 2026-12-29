# 9anJkPeyEc  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"model":"Llama-3.1-8B-Instruct","protocol":"8K"},
    {"model":"Llama-3.1-8B-Instruct","protocol":"16K"},
    {"model":"Llama-3.1-8B-Instruct","protocol":"32K"},
    {"model":"Llama-3.1-8B-Instruct","protocol":"64K"},
    {"model":"Llama-3.1-8B-Instruct","protocol":"128K"},
    {"model":"Llama-3.1-8B-Instruct","protocol":"Avg."},
    {"model":"Qwen3-8B","protocol":"8K"},
    {"model":"Qwen3-8B","protocol":"16K"},
    {"model":"Qwen3-8B","protocol":"32K"},
    {"model":"Qwen3-8B","protocol":"64K"},
    {"model":"Qwen3-8B","protocol":"128K"},
    {"model":"Qwen3-8B","protocol":"Avg."},
], [
    ({"method":"Full Attention"}, "94.4 93.2 87.6 85.0 76.1 87.2 92.9 87.5 87.1 79.0 74.4 84.2"),
    ({"method":"KIVI"}, "93.2 92.4 87.5 82.5 68.5 84.8 89.3 83.3 80.1 72.0 65.5 78.0"),
    ({"method":"PolarQuant"}, "90.9 87.0 83.2 81.2 67.8 82.0 84.6 80.4 80.7 74.1 69.3 77.8"),
    ({"method":"OScaR"}, "93.9 93.0 87.6 84.0 71.7 86.1 90.6 85.2 82.9 73.9 69.5 80.4"),
    ({"method":"PiCoKV"}, "94.0 93.3 87.0 84.3 74.2 86.6 92.6 88.0 86.9 78.3 73.2 83.8"),
    ({"method":"PiCoKV-Fixed"}, "94.2 91.9 86.4 84.7 72.6 85.9 93.1 87.4 86.8 78.1 72.9 83.7"),
],
    benchmark="RULER",
    metric="Average accuracy",
    direction="higher",
    unit="%",
    notes="Mean over 13 tasks.")

table(8, "Table 2", [
    {"benchmark":"InfiniteBench En.Sum","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench En.QA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench En.MC","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench En.Dia","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench Zh.QA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench Code.D","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench Code.R","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench Math.F","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench R.Pass","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench R.Num","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench R.KV","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench Avg.","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Full Attention"}, "28.59 31.28 68.00 19.00 36.99 0.00 4.00 50.00 100.0 98.00 46.00 43.81"),
    ({"method":"KIVI"}, "28.57 30.76 66.00 19.00 36.91 0.00 4.00 51.00 100.0 89.00 0.00 38.66"),
    ({"method":"PolarQuant"}, "26.98 28.91 66.00 17.00 36.79 0.00 5.00 51.00 100.0 79.00 1.00 37.43"),
    ({"method":"OScaR"}, "29.75 33.04 67.00 21.00 36.92 0.00 3.00 50.00 100.0 97.00 10.00 40.70"),
    ({"method":"PiCoKV"}, "28.76 31.57 68.00 19.00 36.17 0.00 3.00 50.00 100.0 98.00 28.00 42.05"),
    ({"method":"PiCoKV-Fixed"}, "28.12 32.13 68.00 18.00 36.60 0.00 4.00 50.00 100.0 99.00 18.00 41.26"),
],
    model="Llama-3.1-8B-Instruct")

table(8, "Table 2", [
    {"benchmark":"InfiniteBench En.Sum","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench En.QA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench En.MC","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench En.Dia","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench Zh.QA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench Code.D","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench Code.R","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench Math.F","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench R.Pass","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench R.Num","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench R.KV","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"InfiniteBench Avg.","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Full Attention"}, "28.73 17.29 69.00 14.00 28.07 9.00 0.00 53.00 100.0 100.0 9.00 38.92"),
    ({"method":"KIVI"}, "28.80 17.56 70.00 12.00 26.83 5.00 0.00 56.00 99.00 100.0 0.00 37.75"),
    ({"method":"PolarQuant"}, "26.80 16.87 70.00 12.00 27.94 6.00 0.00 56.00 100.0 100.0 1.00 37.87"),
    ({"method":"OScaR"}, "27.95 17.70 69.00 12.00 25.64 2.00 0.00 54.00 100.0 100.0 1.00 37.21"),
    ({"method":"PiCoKV"}, "28.64 16.79 70.00 13.00 28.77 11.00 0.00 54.00 100.0 100.0 8.00 39.11"),
    ({"method":"PiCoKV-Fixed"}, "28.33 16.38 70.00 12.00 27.98 10.00 0.00 53.00 100.0 100.0 6.00 38.52"),
],
    model="Qwen3-8B")

coverage("Tables 1–2 include both models, all RULER context lengths and task-level InfiniteBench results. Ablations, plots and appendix benchmarks are excluded.")
