# 2401.07159  Quantized Side Tuning: Fast and Memory-Efficient Tuning of

table(6, "Table 1", [
    {"benchmark":"RTE","metric":"Accuracy","direction":"higher"},
    {"benchmark":"MRPC","metric":"Accuracy","direction":"higher"},
    {"benchmark":"STS-B","metric":"Pearson correlation","direction":"higher"},
    {"benchmark":"CoLA","metric":"Matthews correlation","direction":"higher"},
    {"benchmark":"SST-2","metric":"Accuracy","direction":"higher"},
    {"benchmark":"QNLI","metric":"Accuracy","direction":"higher"},
    {"benchmark":"QQP","metric":"Accuracy","direction":"higher"},
    {"benchmark":"MNLI","metric":"Accuracy","direction":"higher"},
    {"benchmark":"GLUE","metric":"Average score","direction":"higher"},
], [
    ({"method":"QLoRA","model":"OPT-1.3B"}, "81.3±1.6 83.3±1.1 89.9±0.5 62.1±2.3 94.9±0.1 86.3±0.2 87.1±0.1 76.0±0.3 82.6"),
    ({"method":"LST","model":"OPT-1.3B"}, "82.0±2.2 83.1±1.3 88.6±0.4 59.5±3.1 94.4±0.3 86.1±0.3 86.4±0.6 77.8±0.5 82.2"),
    ({"method":"LoRA","model":"OPT-1.3B"}, "82.7±1.9 83.4±0.9 89.3±0.2 62.5±1.7 93.7±0.7 81.4±9.3 86.9±0.3 81.2±0.1 82.6"),
    ({"method":"Adapter","model":"OPT-1.3B"}, "82.2±0.8 82.7±1.4 89.7±1.6 60.6±3.0 93.8±0.2 83.6±0.1 86.3±0.4 80.5±0.1 82.4"),
    ({"method":"QST","model":"OPT-1.3B"}, "79.5±2.5 81.7±1.1 88.4±1.1 59.7±2.9 94.3±0.3 85.7±0.5 84.3±0.7 77.1±0.6 81.3"),
    ({"method":"QLoRA","model":"OPT-2.7B"}, "83.6±1.5 84.8±1.2 91.2±0.6 63.7±2.6 95.6±0.2 88.7±0.1 89.5±0.2 78.3±0.4 84.4"),
    ({"method":"LST","model":"OPT-2.7B"}, "82.5±2.9 83.9±1.5 89.1±0.9 60.7±3.5 95.3±0.4 87.3±0.2 88.8±1.0 80.4±0.7 83.5"),
    ({"method":"LoRA","model":"OPT-2.7B"}, "84.7±1.4 84.6±0.8 90.9±0.1 64.5±2.4 95.3±0.6 83.0±7.4 90.7±0.1 82.6±0.2 84.5"),
    ({"method":"Adapter","model":"OPT-2.7B"}, "84.4±0.7 83.7±1.4 91.5±1.9 63.4±3.8 95.4±0.3 83.6±0.2 90.2±0.3 81.1±0.1 84.2"),
    ({"method":"QST","model":"OPT-2.7B"}, "80.1±2.1 83.7±1.2 88.9±1.4 62.0±3.4 95.2±0.8 86.6±0.9 86.5±0.9 80.4±0.6 83.0"),
    ({"method":"QLoRA","model":"OPT-6.7B"}, "84.5±1.2 85.9±0.7 92.0±0.8 64.3±2.8 96.2±0.1 90.2±0.2 90.7±0.2 79.8±0.3 85.5"),
    ({"method":"QST","model":"OPT-6.7B"}, "80.8±1.4 85.2±1.0 89.6±0.7 62.8±2.6 96.4±0.6 87.3±1.1 89.4±0.8 81.6±0.5 84.2"),
],
    protocol="BF16, batch size 16, sequence length 512")

table(7, "Table 2", [
    {"model":"OPT-1.3B","metric":"Accuracy","direction":"higher"},
    {"model":"OPT-1.3B","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"OPT-2.7B","metric":"Accuracy","direction":"higher"},
    {"model":"OPT-2.7B","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"OPT-6.7B","metric":"Accuracy","direction":"higher"},
    {"model":"OPT-6.7B","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"OPT-13B","metric":"Accuracy","direction":"higher"},
    {"model":"OPT-13B","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"OPT-30B","metric":"Accuracy","direction":"higher"},
    {"model":"OPT-30B","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"OPT-66B","metric":"Accuracy","direction":"higher"},
    {"model":"OPT-66B","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"LLaMA-2-7B","metric":"Accuracy","direction":"higher"},
    {"model":"LLaMA-2-7B","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"LLaMA-2-13B","metric":"Accuracy","direction":"higher"},
    {"model":"LLaMA-2-13B","metric":"Memory","direction":"lower","unit":"GB"},
    {"model":"LLaMA-2-70B","metric":"Accuracy","direction":"higher"},
    {"model":"LLaMA-2-70B","metric":"Memory","direction":"lower","unit":"GB"},
], [
    ({"method":"QLoRA"}, "25.0 6.3 25.2 10.1 25.6 15.5 26.5 25.4 27.7 46.8 36.4 87.5 45.9 15.6 54.7 25.4 64.1 95.5"),
    ({"method":"QST"}, "24.3 3.2 25.5 4.8 26.2 7.2 26.8 12.6 27.3 25.7 36.0 52.3 45.1 7.3 56.8 12.6 63.9 56.0"),
],
    benchmark="MMLU",
    shots="5")

coverage("Tables 1–2 include per-model GLUE scores and uncertainties and MMLU accuracy and memory. Cross-model averages, training cost and ablation panels are omitted.")
