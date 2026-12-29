# CAT-Q
cols = [dict(benchmark=x) for x in ["PIQA","ARC-e","ARC-c","HellaSwag","WinoGrande","Avg"]]
table(6,"Table 1",cols,[
    (dict(model="Qwen3-1.7B",method="W16A16", weight_bits="16", activation_bits="16"), "72.25 69.95 42.66 60.36 61.88 61.42"),
    (dict(model="Qwen3-1.7B",method="CAT-Q", weight_bits="1.58", activation_bits="8"), "68.16 54.94 28.67 47.22 54.62 50.72"),
    (dict(model="Qwen3-1.7B",method="CAT-Q", weight_bits="1.58", activation_bits="16"), "68.40 55.88 28.16 47.77 54.83 51.01"),
    (dict(model="Qwen3-4B",method="W16A16", weight_bits="16", activation_bits="16"), "75.19 78.32 53.84 68.41 65.51 68.25"),
    (dict(model="Qwen3-4B",method="CAT-Q", weight_bits="1.58", activation_bits="8"), "68.65 62.64 35.69 51.48 63.51 56.39"),
    (dict(model="Qwen3-4B",method="CAT-Q", weight_bits="1.58", activation_bits="16"), "70.62 62.29 36.95 53.24 62.19 57.06"),
    (dict(model="Qwen3-8B",method="W16A16", weight_bits="16", activation_bits="16"), "77.42 80.93 56.57 74.92 68.03 71.57"),
    (dict(model="Qwen3-8B",method="CAT-Q", weight_bits="1.58", activation_bits="8"), "72.09 68.94 42.49 58.64 62.67 60.96"),
    (dict(model="Qwen3-8B",method="CAT-Q", weight_bits="1.58", activation_bits="16"), "73.45 69.65 40.70 59.57 65.43 61.76"),
    (dict(model="Qwen3-14B",method="W16A16", weight_bits="16", activation_bits="16"), "79.65 82.83 60.58 78.83 73.16 75.01"),
    (dict(model="Qwen3-14B",method="CAT-Q", weight_bits="1.58", activation_bits="16"), "76.22 72.77 45.22 67.19 68.03 65.88"),
    (dict(model="Qwen3-32B",method="W16A16", weight_bits="16", activation_bits="16"), "81.88 83.12 60.92 82.66 73.56 76.43"),
    (dict(model="Qwen3-32B",method="CAT-Q", weight_bits="1.58", activation_bits="16"), "77.91 78.58 53.41 74.33 71.74 71.19"),
    (dict(model="Llama2-7B",method="W16A16", weight_bits="16", activation_bits="16"), "78.84 74.62 46.42 75.90 69.46 69.04"),
    (dict(model="Llama2-7B",method="CAT-Q", weight_bits="1.58", activation_bits="16"), "72.91 60.06 33.62 60.95 60.93 57.69"),
    (dict(model="Llama2-70B",method="W16A16", weight_bits="16", activation_bits="16"), "82.81 80.85 57.59 83.86 77.58 76.53"),
    (dict(model="Llama2-70B",method="CAT-Q", weight_bits="1.58", activation_bits="16"), "80.34 80.13 53.24 74.56 75.34 72.72"),
    (dict(model="Qwen3-30B-A3B",method="W16A16", weight_bits="16", activation_bits="16"), "80.14 79.25 56.23 77.66 69.93 72.64"),
    (dict(model="Qwen3-30B-A3B",method="CAT-Q", weight_bits="1.58", activation_bits="16"), "74.97 67.55 43.17 63.22 63.85 62.55"),
    (dict(model="RF2-100B-A6.1B",method="W16A16", weight_bits="16", activation_bits="16"), "81.83 81.99 61.01 79.27 70.32 74.88"),
    (dict(model="RF2-100B-A6.1B",method="CAT-Q", weight_bits="1.58", activation_bits="16"), "76.50 70.45 45.05 67.46 63.93 64.68"),
    (dict(model="Qwen3-235B-A22B",method="W16A16", weight_bits="16", activation_bits="16"), "82.92 84.89 65.27 85.87 79.01 79.59"),
    (dict(model="Qwen3-235B-A22B",method="CAT-Q", weight_bits="1.58", activation_bits="16"), "79.16 74.20 48.21 74.02 69.85 69.09"),
],metric="accuracy",direction="higher",unit="%",shots="0",protocol="PTQ comparison")
table(6,"Table 4",cols,[
    (dict(model="Llama2-7B",method="W16A16", weight_bits="16", activation_bits="16"), "78.84 74.62 46.42 75.90 69.46 69.04"),
    (dict(model="Llama2-7B",method="AWQ", weight_bits="2", activation_bits="16"), "50.00 26.52 26.79 26.14 49.64 35.82"),
    (dict(model="Llama2-7B",method="GPTQ", weight_bits="2", activation_bits="16"), "58.32 40.45 21.25 32.59 55.17 41.55"),
    (dict(model="Llama2-7B",method="OmniQuant", weight_bits="2", activation_bits="16"), "65.13 50.13 23.46 40.28 55.88 46.98"),
    (dict(model="Llama2-7B",method="PB-LLM†", mixed_precision="Dual 1-bit", activation_bits="16"), "55.22 29.88 22.01 30.49 50.36 37.59"),
    (dict(model="Llama2-7B",method="BiLLM†", mixed_precision="Dual 1-bit", activation_bits="16"), "60.60 36.20 24.40 34.80 52.40 41.68"),
    (dict(model="Llama2-7B",method="DB-LLM†", mixed_precision="Dual 1-bit", activation_bits="16"), "73.18 45.20 33.53 61.98 61.72 55.12"),
    (dict(model="Llama2-7B",method="SliderQuant", weight_bits="2", activation_bits="16"), "70.78 57.79 31.06 57.15 60.14 55.38"),
    (dict(model="Llama2-7B",method="CAT-Q", weight_bits="1.58", activation_bits="16"), "72.91 60.06 33.62 60.95 60.93 57.69"),
    (dict(model="Llama2-70B",method="W16A16", weight_bits="16", activation_bits="16"), "82.81 80.85 57.59 83.86 77.58 76.53"),
    (dict(model="Llama2-70B",method="GPTQ", weight_bits="2", activation_bits="16"), "49.51 25.08 22.70 25.04 49.57 34.38"),
    (dict(model="Llama2-70B",method="OmniQuant", weight_bits="2", activation_bits="16"), "74.10 67.21 33.28 35.45 64.33 54.87"),
    (dict(model="Llama2-70B",method="DB-LLM†", mixed_precision="Dual 1-bit", activation_bits="16"), "79.27 55.93 44.45 76.16 73.32 65.82"),
    (dict(model="Llama2-70B",method="EfficientQAT‡", weight_bits="2", activation_bits="16"), "80.20 80.01 49.23 61.58 73.64 68.93"),
    (dict(model="Llama2-70B",method="SliderQuant", weight_bits="2", activation_bits="16"), "78.79 77.14 52.71 73.02 73.75 71.08"),
    (dict(model="Llama2-70B",method="CAT-Q", weight_bits="1.58", activation_bits="16"), "80.34 80.13 53.24 74.56 75.34 72.72"),
],metric="accuracy",direction="higher",shots="0",unit="%",notes="W1* denotes mixed precision using binary residuals.")

table(6,"Table 2",cols,[
    (dict(model="BitNetV1-1.3B", method="BitNetV1", training="100B tokens"), "68.80 54.90 24.20 37.70 55.80 48.28"),
    (dict(model="TriLM-1.5B", method="TriLM", training="300B tokens"), "70.30 59.00 24.70 40.90 56.10 50.20"),
    (dict(model="Qwen3-1.7B", method="CAT-Q", training="1M tokens"), "68.40 55.88 28.16 47.77 54.83 51.01"),
    (dict(model="BitNetV1-3.9B", method="BitNetV1", training="100B tokens"), "73.20 64.20 28.70 44.20 60.50 54.16"),
    (dict(model="TriLM-3.9B", method="TriLM", training="300B tokens"), "74.44 66.00 31.90 48.30 62.10 56.55"),
    (dict(model="TequilaLLM-3B", method="TequilaLLM", training="10B tokens"), "73.90 70.20 34.60 46.40 62.70 57.60"),
    (dict(model="Qwen3-4B", method="CAT-Q", training="1M tokens"), "70.62 62.29 36.95 53.24 62.19 57.06"),
    (dict(model="Qwen3-4B", method="CAT-Q", training="2M tokens"), "71.55 66.41 39.08 55.01 61.96 58.80"),
    (dict(model="BitNetV1-7B", method="BitNetV1", training="100B tokens"), "74.37 59.51 31.74 61.49 59.98 57.42"),
    (dict(model="TernaryLLM-8B+KD", method="TernaryLLM", training="1T tokens"), "73.70 61.20 36.40 63.90 65.00 60.04"),
    (dict(model="Qwen3-8B", method="CAT-Q", training="1M tokens"), "73.45 69.65 40.70 59.57 65.43 61.76"),
],metric="accuracy",direction="higher",unit="%",shots="0",weight_bits="1.58",activation_bits="16")
table(6,"Table 3",cols,[
    (dict(model="BitNetV2-1.3B", method="BitNetV2", training="100B tokens"), "69.42 49.96 27.90 48.37 57.22 50.57"),
    (dict(model="Qwen3-1.7B", method="CAT-Q", training="1M tokens"), "68.16 54.94 28.67 47.22 54.62 50.72"),
    (dict(model="BitNetV2-3B", method="BitNetV2", training="100B tokens"), "71.33 55.56 30.55 57.19 58.72 54.67"),
    (dict(model="Qwen3-4B", method="CAT-Q", training="1M tokens"), "68.65 62.64 35.69 51.48 63.51 56.39"),
    (dict(model="BitNetV2-7B", method="BitNetV2", training="100B tokens"), "74.10 58.54 32.94 61.08 61.48 57.63"),
    (dict(model="Qwen3-8B", method="CAT-Q", training="1M tokens"), "72.09 68.94 42.49 58.64 62.67 60.96"),
],metric="accuracy",direction="higher",unit="%",shots="0",weight_bits="1.58",activation_bits="8")
table(9,"Table 13",[dict(model=m,hardware=h) for m in ["Qwen3-4B","Llama2-7B"] for h in ["Intel Core i9-13900KF","NVIDIA GeForce RTX 4090"]],[
    (dict(method="W4A16 (Q4 K M)"), "19.31 225.91 11.83 174.34"),
    (dict(method="W2A16 (Q2 K M)"), "23.84 268.51 17.01 210.72"),
    (dict(method="CAT-Q",notes="TQ1 0 on CPU and TQ2 0 on GPU."), "37.35 320.34 26.30 281.66"),
],benchmark="llama.cpp decoding",metric="Throughput",unit="tokens/s",direction="higher",protocol="Batch 1, generation length 512")
coverage("Tables 1–4 and Table 13 throughput. Ablations, deployment memory and plots excluded.")
