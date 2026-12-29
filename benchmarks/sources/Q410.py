# Q410  ChunkKV: Semantic-Preserving KV Cache Compression for Efficient Long-Context LLM Inference

table(5, "Table 3", [
    {"method":"FullKV"},
], [
    ({"model":"DeepSeek-R1-Distill-Llama-8B","benchmark":"GSM8K"}, "69.4%"),
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"GSM8K"}, "79.5%"),
    ({"model":"LlaMa-3-8B-Instruct","benchmark":"GSM8K"}, "76.8%"),
    ({"model":"Qwen2-7B-Instruct","benchmark":"GSM8K"}, "71.1%"),
],
    metric="Accuracy",
    direction="higher")

table(5, "Table 3", [
    {"method":"StreamingLLM"},
    {"method":"H2O"},
    {"method":"SnapKV"},
    {"method":"PyramidKV"},
    {"method":"ChunkKV"},
], [
    ({"model":"DeepSeek-R1-Distill-Llama-8B","benchmark":"GSM8K","protocol":"Ratio 10%"}, "51.6% 55.6% 57.6% 62.6% 65.7%"),
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"GSM8K","protocol":"Ratio 30%"}, "70.5% 72.2% 76.1% 77.1% 77.3%"),
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"GSM8K","protocol":"Ratio 20%"}, "63.8% 64.0% 68.8% 71.4% 77.6%"),
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"GSM8K","protocol":"Ratio 10%"}, "47.8% 45.0% 50.3% 48.2% 65.7%"),
    ({"model":"LlaMa-3-8B-Instruct","benchmark":"GSM8K","protocol":"Ratio 30%"}, "70.6% 73.6% 70.2% 68.2% 74.6%"),
    ({"model":"Qwen2-7B-Instruct","benchmark":"GSM8K","protocol":"Ratio 30%"}, "70.8% 61.2% 70.8% 64.7% 73.5%"),
],
    metric="Accuracy",
    direction="higher")

table(6, "Table 4", [
    {"method":"FullKV"},
], [
    ({"model":"DeepSeek-R1-Distill-Llama-8B","benchmark":"GSM8K"}, "71.2%"),
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"GSM8K"}, "82.4%"),
],
    metric="Accuracy",
    direction="higher",
    shots="50")

table(6, "Table 4", [
    {"method":"StreamingLLM"},
    {"method":"H2O"},
    {"method":"SnapKV"},
    {"method":"PyramidKV"},
    {"method":"ChunkKV"},
], [
    ({"model":"DeepSeek-R1-Distill-Llama-8B","benchmark":"GSM8K","protocol":"Ratio 10%"}, "63.2% 54.2% 54.1% 59.2% 68.2%"),
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"GSM8K","protocol":"Ratio 10%"}, "74.3% 51.2% 68.2% 70.3% 79.3%"),
],
    metric="Accuracy",
    direction="higher",
    shots="50")

table(6, "Table 5", [
    {"method":"FullKV"},
], [
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"JailbreakV"}, "88.9%"),
],
    metric="Reported task score",
    direction="higher")

table(6, "Table 5", [
    {"method":"StreamingLLM"},
    {"method":"H2O"},
    {"method":"SnapKV"},
    {"method":"PyramidKV"},
    {"method":"ChunkKV"},
], [
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"JailbreakV","protocol":"Ratio 20%"}, "65.0% 71.7% 88.0% 87.5% 89.0%"),
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"JailbreakV","protocol":"Ratio 10%"}, "53.1% 65.4% 84.3% 85.5% 87.9%"),
],
    metric="Reported task score",
    direction="higher")

table(7, "Table 6", [
    {"method":"FullKV"},
], [
    ({"model":"LlaMa-3-8B-Instruct","benchmark":"LongBench"}, "41.46"),
    ({"model":"Mistral-7B-Instruct-v0.3","benchmark":"LongBench"}, "48.08"),
    ({"model":"Qwen2-7B-Instruct","benchmark":"LongBench"}, "40.71"),
    ({"model":"Qwen2-7B-Instruct","benchmark":"LongBench-ZH"}, "38.60"),
],
    metric="LongBench score",
    direction="higher")

table(7, "Table 6", [
    {"method":"StreamingLLM"},
    {"method":"H2O"},
    {"method":"SnapKV"},
    {"method":"PyramidKV"},
    {"method":"ChunkKV"},
], [
    ({"model":"LlaMa-3-8B-Instruct","benchmark":"LongBench","protocol":"Ratio 10%"}, "-13.80% -10.61% -3.16% -3.33% -2.29%"),
    ({"model":"LlaMa-3-8B-Instruct","benchmark":"LongBench","protocol":"Ratio 20%"}, "-6.42% -8.85% -2.24% -2.00% -1.74%"),
    ({"model":"LlaMa-3-8B-Instruct","benchmark":"LongBench","protocol":"Ratio 30%"}, "-2.36% -5.38% -0.07% -0.22% +0.31%"),
    ({"model":"Mistral-7B-Instruct-v0.3","benchmark":"LongBench","protocol":"Ratio 10%"}, "-16.58% -9.30% -3.54% -3.52% -2.85%"),
    ({"model":"Qwen2-7B-Instruct","benchmark":"LongBench","protocol":"Ratio 10%"}, "-5.28% -0.64% -0.39% -0.98% +0.42%"),
    ({"model":"Qwen2-7B-Instruct","benchmark":"LongBench-ZH","protocol":"Ratio 10%"}, "-15.95% -5.31% +0.18% -5.31% +2.20%"),
],
    metric="Performance gap vs FullKV",
    direction="higher")

table(7, "Table 7", [
    {"method":"FullKV"},
], [
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"NIAH"}, "74.6%"),
    ({"model":"Mistral-7B-Instruct","benchmark":"NIAH"}, "99.8%"),
],
    metric="Accuracy",
    direction="higher",
    evaluator="GPT-4o-mini",
    notes="Table 7 labels the model LlaMa-3.1-8B-Instruct. The nearby prose says LLaMA-3-8B-Instruct. The table labels are retained.")

table(7, "Table 7", [
    {"method":"StreamingLLM"},
    {"method":"H2O"},
    {"method":"SnapKV"},
    {"method":"PyramidKV"},
    {"method":"ChunkKV"},
], [
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"NIAH","protocol":"KV cache size 512"}, "32.0% 68.6% 71.2% 72.6% 74.5%"),
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"NIAH","protocol":"KV cache size 256"}, "28.0% 61.7% 68.8% 69.5% 74.1%"),
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"NIAH","protocol":"KV cache size 128"}, "23.7% 47.9% 58.9% 65.1% 73.8%"),
    ({"model":"LlaMa-3.1-8B-Instruct","benchmark":"NIAH","protocol":"KV cache size 96"}, "21.5% 41.0% 56.2% 63.2% 70.3%"),
    ({"model":"Mistral-7B-Instruct","benchmark":"NIAH","protocol":"KV cache size 128"}, "44.3% 88.2% 91.6% 99.3% 99.8%"),
],
    metric="Accuracy",
    direction="higher",
    evaluator="GPT-4o-mini",
    notes="Table 7 labels the model LlaMa-3.1-8B-Instruct. The nearby prose says LLaMA-3-8B-Instruct. The table labels are retained.")

table(8, "Table 8", [
    {"metric":"Latency","direction":"lower","unit":"s"},
    {"metric":"Throughput","direction":"higher","unit":"T/S"},
], [
    ({"method":"FullKV","protocol":"Input 4096, output 1024"}, "43.60 105.92"),
    ({"method":"ChunkKV","protocol":"Input 4096, output 1024"}, "37.52(13.9%) 118.85(12.2%)"),
    ({"method":"ChunkKV_reuse","protocol":"Input 4096, output 1024"}, "37.35(14.3%) 124.09(17.2%)"),
    ({"method":"FullKV","protocol":"Input 4096, output 4096"}, "175.50 37.73"),
    ({"method":"ChunkKV","protocol":"Input 4096, output 4096"}, "164.55(6.2%) 40.58(7.6%)"),
    ({"method":"ChunkKV_reuse","protocol":"Input 4096, output 4096"}, "162.85(7.2%) 41.12(9.0%)"),
    ({"method":"FullKV","protocol":"Input 8192, output 1024"}, "46.48 184.08"),
    ({"method":"ChunkKV","protocol":"Input 8192, output 1024"}, "37.83(18.6%) 228.96(24.4%)"),
    ({"method":"ChunkKV_reuse","protocol":"Input 8192, output 1024"}, "36.85(20.7%) 232.99(26.5%)"),
    ({"method":"FullKV","protocol":"Input 8192, output 4096"}, "183.42 55.93"),
    ({"method":"ChunkKV","protocol":"Input 8192, output 4096"}, "164.78(10.2%) 65.14(16.5%)"),
    ({"method":"ChunkKV_reuse","protocol":"Input 8192, output 4096"}, "162.15(11.6%) 66.05(18.1%)"),
],
    model="LLaMA3-8B-Instruct",
    hardware="A40 GPU",
    benchmark="Latency and throughput comparison",
    notes="Batch size 1, Flash Attention 2, 10 repeats, reuse layer 2. Parentheses show improvements over FullKV.")

table(8, "Table 9", [
    {"method":"ChunkKV baseline"},
    {"method":"ChunkKV index reuse"},
], [
    ({"model":"LLaMA-3-8B-Inst","benchmark":"LongBench"}, "40.51 40.27−0.59%"),
    ({"model":"Mistral-7B-Inst","benchmark":"LongBench"}, "46.71 46.43−0.59%"),
    ({"model":"Qwen2-7B-Inst","benchmark":"LongBench"}, "40.88 40.76−0.29%"),
    ({"model":"LLaMA-3-8B-Inst","benchmark":"GSM8K"}, "74.5 74.6+0.13%"),
    ({"model":"Qwen2-7B-Inst","benchmark":"GSM8K"}, "71.2 71.2+0.00%"),
],
    metric="Reported task score",
    direction="higher",
    notes="Signed suffixes are relative changes for index reuse across two layers.")

table(9, "Table 10", [
    {"method":"Full KV"},
    {"format":"size=3","method":"Chunk KV"},
    {"format":"size=5","method":"Chunk KV"},
    {"format":"size=10","method":"Chunk KV"},
    {"format":"size=20","method":"Chunk KV"},
    {"format":"size=30","method":"Chunk KV"},
    {"method":"SnapKV"},
    {"method":"H2O"},
], [
    ({"model":"LLaMA-3-8B-Instruct","benchmark":"LongBench"}, "41.46 40.49 40.47 40.51 40.05 39.57 40.15 37.06"),
    ({"model":"Mistral-7B-Instruct","benchmark":"LongBench"}, "48.08 46.45 46.51 46.71 46.42 45.98 46.38 43.61"),
    ({"model":"LLaMA-3-8B-Instruct","benchmark":"NIAH"}, "74.6 65.6 69.1 73.8 72.0 71.2 58.9 47.9"),
    ({"model":"Mistral-7B-Instruct","benchmark":"NIAH"}, "99.8 98.1 99.2 99.8 99.8 99.1 91.6 88.2"),
],
    metric="Reported task score",
    direction="higher")

table(9, "Table 11", [
    {"metric":"Prefilling time","direction":"lower","unit":"s"},
    {"metric":"Cache size","direction":"lower","unit":"GB"},
    {"metric":"TTFT","direction":"lower","unit":"s"},
    {"metric":"TPOT","direction":"lower","unit":"ms"},
    {"metric":"Total generation time","direction":"lower","unit":"s"},
], [
    ({"method":"FullKV"}, "1.5621 1.0000 1.6013 45.9421 184.2934"),
    ({"method":"KIVI","kv_bits":"2"}, "1.4024 0.1563 1.4325 54.9561 226.5234"),
    ({"method":"KIVI","kv_bits":"4"}, "1.3916 0.2813 1.4146 52.0510 214.5634"),
    ({"method":"ChunkKV","format":"Ratio 10%"}, "1.3653 0.1000 1.3914 39.8702 164.6600"),
],
    model="LlaMa-3-8B-Instruct",
    benchmark="KV compression efficiency",
    protocol="Prompt 8192, output 4096",
    notes="The authors report a different Python environment for KIVI and warn that these times are unaligned with Table 8.")

table(10, "Table 12", [
    {"split":"Single-Doc QA"},
    {"split":"Multi-Doc QA"},
    {"split":"Summarization"},
    {"split":"Few-shot"},
    {"split":"Synthetic"},
    {"split":"Code"},
    {"split":"Avg. Score ↑"},
], [
    ({"method":"FullKV"}, "32.19 34.59 24.96 68.48 36.96 54.41 41.46"),
    ({"method":"SnapKV (10% Ratio)"}, "28.11 32.55 24.12 67.81 36.01 55.67 40.15"),
    ({"method":"Hybrid Model (10% Ratio)"}, "28.38 30.37 24.54 67.87 36.37 55.32 39.80"),
    ({"method":"ChunkKV (10% Ratio)"}, "28.50 33.46 22.20 67.62 37.47 58.98 40.51"),
],
    model="LLaMA-3-8B-Instruct",
    benchmark="LongBench",
    metric="Reported task score",
    direction="higher",
    notes="The hybrid applies ChunkKV in layers 1–16 and SnapKV in layers 17–32.")

coverage("Tables 3–12 cover the task, reuse, efficiency and hybrid comparisons. Table 6 gives percentage gaps beside absolute full-cache references. The method inventory, retained-index analysis and supplementary tables are excluded.")
