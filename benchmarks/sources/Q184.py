# Q184  SALE : Low-bit Estimation for Efficient Sparse Attention in Long-context LLM Prefilling

table(6, "Table 1", [
    {"model":"Llama-3.1","method":"FA2"},
    {"model":"Llama-3.1","method":"MInfer"},
    {"model":"Llama-3.1","method":"Flex"},
    {"model":"Llama-3.1","method":"Sparge"},
    {"model":"Llama-3.1","method":"SALE"},
    {"model":"Qwen-3","method":"FA2"},
    {"model":"Qwen-3","method":"MInfer"},
    {"model":"Qwen-3","method":"Flex"},
    {"model":"Qwen-3","method":"Sparge"},
    {"model":"Qwen-3","method":"SALE"},
], [
    ({"benchmark":"LongBench NarrativeQA"}, "29.93 24.92 28.29 29.62 28.95 27.99 27.63 23.82 25.29 26.67"),
    ({"benchmark":"LongBench Qasper"}, "44.82 44.29 44.55 43.73 45.33 44.40 43.80 37.93 42.31 42.81"),
    ({"benchmark":"LongBench MultiFieldQA"}, "54.65 53.71 55.34 56.02 55.18 51.49 50.30 50.30 49.61 51.17"),
    ({"benchmark":"LongBench HotpotQA"}, "55.81 52.00 55.38 54.57 55.83 58.30 57.72 54.62 53.17 57.15"),
    ({"benchmark":"LongBench 2WikiMQA"}, "46.16 44.10 43.43 47.08 42.61 42.51 41.93 35.96 35.84 42.13"),
    ({"benchmark":"LongBench MuSiQue"}, "30.41 25.72 30.07 31.40 30.10 22.85 22.17 19.54 23.07 23.12"),
    ({"benchmark":"LongBench GovReport"}, "35.29 35.09 34.64 35.04 35.45 30.61 30.56 30.00 29.22 30.42"),
    ({"benchmark":"LongBench QMSum"}, "25.25 25.47 25.83 25.12 25.33 22.76 22.66 22.99 22.13 22.73"),
    ({"benchmark":"LongBench TREC"}, "72.50 72.00 70.50 71.00 70.50 74.50 75.50 74.00 74.00 74.00"),
    ({"benchmark":"LongBench TriviaQA"}, "91.65 91.18 89.81 92.68 90.47 87.99 88.68 87.54 88.51 88.43"),
    ({"benchmark":"LongBench SAMSum"}, "43.67 43.73 43.18 43.18 44.19 45.35 45.47 45.25 45.62 45.51"),
    ({"benchmark":"LongBench LSHT"}, "46.50 46.00 41.00 45.50 46.50 43.50 41.25 35.50 40.25 42.50"),
    ({"benchmark":"LongBench Count"}, "6.72 3.25 2.59 5.89 7.09 1.33 1.08 0.00 0.67 2.58"),
    ({"benchmark":"LongBench Retrieval"}, "99.50 97.00 82.00 84.00 100.00 100.00 100.00 56.50 91.50 100.00"),
    ({"benchmark":"LongBench Average"}, "48.77 47.03 46.18 47.48 48.39 46.68 46.34 40.99 44.42 46.37"),
],
    metric="Score",
    direction="higher")

table(6, "Table 2", [
    {"model":"Llama-3.1","method":"FA2"},
    {"model":"Llama-3.1","method":"MInfer"},
    {"model":"Llama-3.1","method":"Flex"},
    {"model":"Llama-3.1","method":"Sparge"},
    {"model":"Llama-3.1","method":"SALE"},
    {"model":"Qwen-3","method":"FA2"},
    {"model":"Qwen-3","method":"MInfer"},
    {"model":"Qwen-3","method":"Flex"},
    {"model":"Qwen-3","method":"Sparge"},
    {"model":"Qwen-3","method":"SALE"},
], [
    ({"benchmark":"InfiniteBench Retrieve.KV"}, "55.60 20.00 38.00 47.20 56.40 52.00 48.00 58.00 32.00 55.00"),
    ({"benchmark":"InfiniteBench En.MC"}, "67.25 55.02 68.56 66.38 66.38 64.00 60.00 59.00 57.00 64.00"),
    ({"benchmark":"InfiniteBench Math.Find"}, "34.29 34.86 30.00 34.57 30.57 27.00 27.00 29.00 17.00 28.00"),
    ({"benchmark":"InfiniteBench En.QA"}, "15.12 13.96 14.18 13.51 13.19 8.27 7.10 7.71 7.78 7.49"),
    ({"benchmark":"InfiniteBench En.Dia"}, "16.50 13.50 17.00 17.50 19.00 8.00 8.00 6.00 7.00 6.00"),
    ({"benchmark":"InfiniteBench Average"}, "37.75 27.47 33.55 35.83 37.11 31.85 30.02 31.94 24.14 32.09"),
],
    metric="Score",
    direction="higher")

table(7, "Table 3", [
    {"model":"Llama-3.1","method":"FA2"},
    {"model":"Llama-3.1","method":"MInfer"},
    {"model":"Llama-3.1","method":"Flex"},
    {"model":"Llama-3.1","method":"Sparge"},
    {"model":"Llama-3.1","method":"SALE"},
    {"model":"Qwen-3","method":"FA2"},
    {"model":"Qwen-3","method":"MInfer"},
    {"model":"Qwen-3","method":"Flex"},
    {"model":"Qwen-3","method":"Sparge"},
    {"model":"Qwen-3","method":"SALE"},
], [
    ({"benchmark":"RULER 8K"}, "92.10 92.52 91.44 92.68 91.68 95.46 95.95 92.77 71.06 96.04"),
    ({"benchmark":"RULER 16K"}, "89.56 87.41 90.54 89.83 89.51 94.27 95.09 93.49 81.99 93.62"),
    ({"benchmark":"RULER 32K"}, "84.43 84.17 85.74 84.15 85.22 93.17 91.42 91.63 81.33 92.68"),
    ({"benchmark":"RULER 64K"}, "80.81 81.54 80.46 80.03 82.12 90.24 87.26 88.68 86.22 90.10"),
    ({"benchmark":"RULER 128K"}, "72.43 61.41 72.57 71.91 74.81 83.82 82.17 80.46 80.45 83.47"),
    ({"benchmark":"RULER Average"}, "83.86 81.41 84.15 83.72 84.67 91.39 90.38 89.41 80.21 91.18"),
],
    metric="Score",
    direction="higher")

coverage("Tables 1–3 include all task and context scores plus averages. Speedup rows and latency tables are omitted.")
