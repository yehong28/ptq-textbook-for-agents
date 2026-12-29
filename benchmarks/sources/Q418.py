# Q418  SmallKV: Small Model Assisted Compensation of KV Cache Compression for Efficient LLM Inference

table(8, "Table 1", [
    {"benchmark":"LongBench","split":"Single-Doc QA / Nar.QA"},
    {"benchmark":"LongBench","split":"Single-Doc QA / Qasper"},
    {"benchmark":"LongBench","split":"Single-Doc QA / Mul.QA"},
    {"benchmark":"LongBench","split":"Single-Doc QA / AVG"},
    {"benchmark":"LongBench","split":"Multi-Doc QA / Hot.QA"},
    {"benchmark":"LongBench","split":"Multi-Doc QA / 2Wi.QA"},
    {"benchmark":"LongBench","split":"Multi-Doc QA / Musique"},
    {"benchmark":"LongBench","split":"Multi-Doc QA / AVG"},
    {"benchmark":"LongBench","split":"Summarization / QMSum"},
    {"benchmark":"LongBench","split":"Summarization / M.News"},
    {"benchmark":"LongBench","split":"Summarization / GovRe."},
    {"benchmark":"LongBench","split":"Summarization / AVG"},
    {"benchmark":"LongBench","split":"Few-shot Learning / Tri.QA"},
    {"benchmark":"LongBench","split":"Few-shot Learning / TREC"},
    {"benchmark":"LongBench","split":"Few-shot Learning / SAMSum"},
    {"benchmark":"LongBench","split":"Few-shot Learning / AVG"},
    {"benchmark":"LongBench","split":"Code Completion / LCC"},
    {"benchmark":"LongBench","split":"Code Completion / Repo."},
    {"benchmark":"LongBench","split":"Code Completion / AVG"},
], [
    ({"method":"SmallKV","protocol":"KV cache budget τ = 0.3"}, "20.81 42.53 48.82 37.39 46.71 51.51 23.76 40.66 23.15 23.55 19.55 22.08 86.42 71 48.31 68.58 57.79 55.87 56.83"),
    ({"method":"H2O","protocol":"KV cache budget τ = 0.3"}, "22.14 33.11 45.17 33.47 44.14 48.44 20.85 37.81 21.91 23.51 19.98 21.35 85.22 73 45.27 67.83 58.62 55.04 56.83"),
    ({"method":"Pyramid.","protocol":"KV cache budget τ = 0.3"}, "22.36 32.19 45.14 33.23 44.14 46.01 20.77 36.97 21.33 22.97 20.08 21.46 85.42 72 46.03 67.82 58.58 55.67 57.13"),
    ({"method":"SmallKV","protocol":"KV cache budget τ = 0.1"}, "19.85 42.12 49.63 37.20 47.74 51.51 23.26 40.84 22.84 22.92 18.90 21.55 86.49 71 47.68 68.39 58.77 55.14 56.96"),
    ({"method":"H2O","protocol":"KV cache budget τ = 0.1"}, "14.13 23.50 40.22 25.95 41.25 37.89 18.38 32.51 20.50 23.22 20.34 21.35 84.44 51 43.69 59.71 41.33 44.90 43.12"),
    ({"method":"Pyramid.","protocol":"KV cache budget τ = 0.1"}, "14.12 25.78 39.50 26.47 41.52 39.63 16.14 32.43 20.03 23.15 20.38 21.19 85.04 50 42.66 59.23 41.28 46.40 43.84"),
    ({"method":"SmallKV","protocol":"KV cache budget τ = 0.05"}, "18.48 40.78 40.16 33.14 45.39 47.31 19.92 37.54 22.35 19.47 18.70 20.17 86.99 71 47.04 68.34 53.67 53.40 53.54"),
    ({"method":"H2O","protocol":"KV cache budget τ = 0.05"}, "12.85 14.36 31.00 19.40 33.23 27.98 11.22 24.14 19.18 20.04 19.58 19.60 59.54 30 34.94 41.49 31.44 35.52 33.48"),
    ({"method":"Pyramid.","protocol":"KV cache budget τ = 0.05"}, "13.79 11.43 30.06 18.43 36.42 26.67 9.60 24.23 19.14 20.36 19.76 19.75 61.86 33 35.43 43.43 28.24 29.02 28.63"),
    ({"method":"Full","protocol":"Full KV cache"}, "24.26 43.48 49.39 39.04 44.57 52.76 25.02 40.78 23.88 22.98 20.08 22.31 87.19 78 45.03 70.07 58.26 55.64 56.95"),
],
    model="Qwen2-7B",
    metric="LongBench score",
    direction="higher",
    notes="SmallKV uses the auxiliary Qwen2-0.5B. AVG is per subtask group. Pyramid. is the table abbreviation.")

table(9, "Table 2", [
    {"metric":"TPOT","direction":"lower","unit":"ms"},
    {"metric":"TTFT","direction":"lower","unit":"s"},
    {"metric":"Throughput","direction":"higher","unit":"tokens/s"},
], [
    ({"method":"Accelerate (Eager)","protocol":"Batch 64, prefill 2048, decode 256"}, "59.4 22.15 62.27(1.00x)"),
    ({"method":"Accelerate (Flash)","protocol":"Batch 64, prefill 2048, decode 256"}, "44.6 1.09 188.23(3.02x)"),
    ({"method":"H2O (20%)","protocol":"Batch 64, prefill 2048, decode 256"}, "30.5 22.55 76.32(1.23x)"),
    ({"method":"SmallKV (20%)","protocol":"Batch 64, prefill 2048, decode 256"}, "36.3 2.71 195.50(3.14x)"),
    ({"method":"Accelerate (Eager)","protocol":"Batch 4, prefill 16384, decode 512"}, "42.7 14.28 474.21(1.00x)"),
    ({"method":"Accelerate (Flash)","protocol":"Batch 4, prefill 16384, decode 512"}, "31.3 1.41 990.39(2.09x)"),
    ({"method":"H2O (20%)","protocol":"Batch 4, prefill 16384, decode 512"}, "20.4 14.32 689.07(1.45x)"),
    ({"method":"SmallKV (20%)","protocol":"Batch 4, prefill 16384, decode 512"}, "24.2 1.94 1203.42(2.54x)"),
],
    benchmark="Synthetic fixed-length prompts and outputs",
    model="Qwen2-7B",
    hardware="NVIDIA A100",
    notes="Parentheses give the throughput multiple. SmallKV includes the cost of Qwen2-0.5B.")

coverage("Both Table 1 and Table 2 are included, with full cache and all baselines. Quality curves and supplementary tables are excluded.")
