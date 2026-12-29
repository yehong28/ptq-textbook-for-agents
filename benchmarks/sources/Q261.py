# Q261  AutoQRA: Joint Optimization of Mixed-Precision Quantization and Low-rank Adapters for Efficient LLM Fine-Tuning

table(7, "Table 1", [
    {"model":"LLaMA3.1-8B","metric":"Task-average accuracy","direction":"higher","unit":"%"},
    {"model":"LLaMA3.1-8B","metric":"Average weight precision","direction":"lower","unit":"bits"},
    {"model":"LLaMA3.1-8B","metric":"Average LoRA rank"},
    {"model":"LLaMA3.1-8B","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"LLaMA3.2-3B","metric":"Task-average accuracy","direction":"higher","unit":"%"},
    {"model":"LLaMA3.2-3B","metric":"Average weight precision","direction":"lower","unit":"bits"},
    {"model":"LLaMA3.2-3B","metric":"Average LoRA rank"},
    {"model":"LLaMA3.2-3B","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"Qwen2.5-7B","metric":"Task-average accuracy","direction":"higher","unit":"%"},
    {"model":"Qwen2.5-7B","metric":"Average weight precision","direction":"lower","unit":"bits"},
    {"model":"Qwen2.5-7B","metric":"Average LoRA rank"},
    {"model":"Qwen2.5-7B","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"Qwen2.5-3B","metric":"Task-average accuracy","direction":"higher","unit":"%"},
    {"model":"Qwen2.5-3B","metric":"Average weight precision","direction":"lower","unit":"bits"},
    {"model":"Qwen2.5-3B","metric":"Average LoRA rank"},
    {"model":"Qwen2.5-3B","metric":"Memory","direction":"lower","unit":"GB"},
], [
    ({"method":"LoRA (FP16)"}, "69.94 16.00 16.00 20.50 65.40 16.00 16.00 10.40 71.33 16.00 16.00 20.20 65.53 16.00 16.00 10.84"),
    ({"method":"QLoRA (4-bit)"}, "67.45 4.00 16.00 15.22 64.43 4.00 16.00 8.90 69.01 4.00 16.00 15.60 62.89 4.00 16.00 8.16"),
    ({"method":"AdaLoRA (4-bit)"}, "66.36 4.00 15.84 14.92 61.88 4.00 15.73 8.60 69.05 4.00 15.65 15.40 62.51 4.00 15.92 8.70"),
    ({"method":"LoftQ (4-bit)"}, "68.65 4.00 16.00 15.13 64.91 4.00 16.00 8.83 69.35 4.00 16.00 15.33 62.71 4.00 16.00 8.21"),
    ({"method":"LQ-LoRA"}, "67.82 3.78 16.00 20.12 63.63 3.85 16.00 7.12 66.91 3.85 16.00 18.52 62.86 3.63 16.00 7.05"),
    ({"method":"AMQ+LoRA"}, "67.75 3.88 16.00 14.45 63.31 3.91 16.00 7.22 70.86 3.91 16.00 14.90 63.30 4.00 16.00 8.17"),
    ({"method":"AMQ+AdaLoRA"}, "67.63 3.93 10.18 14.40 63.38 3.96 9.68 7.25 70.66 3.96 10.18 14.70 64.88 3.80 15.84 8.65"),
    ({"method":"AutoQRA (≤4-bit)"}, "69.83 3.75 10.50 13.08 65.58 3.64 11.14 6.72 71.35 3.71 10.57 11.95 66.33 3.72 9.78 6.45"),
    ({"method":"AutoQRA (Opt)"}, "70.45 5.25 12.25 17.32 66.16 5.14 12.57 8.41 73.19 5.36 12.70 17.24 68.05 5.22 12.00 8.31"),
],
    benchmark="Eight downstream tasks",
    training="Alpaca52k and HC3",
    hardware="NVIDIA A100",
    protocol="Zero-/few-shot")

coverage("Table 1 covers the four backbones, all method rows and both quality and resource fields. Overhead and generalization tables are omitted.")
