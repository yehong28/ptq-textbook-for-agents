# Q340 | Birder: Communication-Efficient 1-bit Adaptive Optimizer for Practical Distributed DNN Training

table(
    7, "Table 1",
    [
        {"metric": "Throughput","unit": "samples/s","protocol": "32 samples per GPU"},
        {"metric": "Top-1 accuracy","direction": "higher","unit": "%","protocol": "32 samples per GPU"},
        {"metric": "Throughput","unit": "samples/s","protocol": "128 samples per GPU"},
        {"metric": "Top-1 accuracy","direction": "higher","unit": "%","protocol": "128 samples per GPU"},
    ],
    [
        ({"method": "SGDM","hardware": "8 GPUs"}, "3693 76.19 5272 75.05"),
        ({"method": "1-bit Adam","hardware": "8 GPUs"}, "3243 75.55 5229 75.42"),
        ({"method": "Birder","hardware": "8 GPUs"}, "3462 75.98 5251 75.45"),
        ({"method": "SGDM","hardware": "16 GPUs"}, "2959 75.96 6189 74.61"),
        ({"method": "1-bit Adam","hardware": "16 GPUs"}, "4745 75.33 8836 75.05"),
        ({"method": "Birder","hardware": "16 GPUs"}, "6015 75.53 9633 75.09"),
        ({"method": "SGDM","hardware": "32 GPUs"}, "4270 75.47 9909 74.54"),
        ({"method": "1-bit Adam","hardware": "32 GPUs"}, "7268 75.18 13827 74.62"),
        ({"method": "Birder","hardware": "32 GPUs"}, "9416 75.27 15950 74.82"),
        ({"method": "SGDM","hardware": "64 GPUs"}, "6189 75.37 16640 74.22"),
        ({"method": "1-bit Adam","hardware": "64 GPUs"}, "5546 75.54 16426 74.14"),
        ({"method": "Birder","hardware": "64 GPUs"}, "15253 75.30 23727 74.24"),
    ],
    model="ResNet-50",
    benchmark="ILSVRC2012",
    training="From scratch",
    direction="higher",
)

table(
    8, "Table 2",
    [
        {"metric": "Throughput","unit": "samples/s"},
        {"metric": "F1","unit": "%"},
        {"metric": "Exact match","unit": "%"},
    ],
    [
        ({"method": "BertAdam","hardware": "8 GPUs"}, "413 88.13 80.59"),
        ({"method": "1-bit Adam","hardware": "8 GPUs"}, "358 88.05 80.06"),
        ({"method": "Birder","hardware": "8 GPUs"}, "412 88.71 81.18"),
        ({"method": "BertAdam","hardware": "16 GPUs"}, "84 88.47 81.07"),
        ({"method": "1-bit Adam","hardware": "16 GPUs"}, "213 87.87 80.31"),
        ({"method": "Birder","hardware": "16 GPUs"}, "431 88.31 80.80"),
        ({"method": "BertAdam","hardware": "32 GPUs"}, "119 88.38 80.94"),
        ({"method": "1-bit Adam","hardware": "32 GPUs"}, "274 87.78 80.08"),
        ({"method": "Birder","hardware": "32 GPUs"}, "730 88.08 80.50"),
        ({"method": "BertAdam","hardware": "64 GPUs"}, "158 88.13 80.94"),
        ({"method": "1-bit Adam","hardware": "64 GPUs"}, "252 87.33 79.67"),
        ({"method": "Birder","hardware": "64 GPUs"}, "990 88.28 80.75"),
    ],
    model="BERT-base",
    benchmark="SQuAD 1.1",
    training="Fine-tuning",
    direction="higher",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 8). Communication precision belongs to the optimizer. Throughput multiples are omitted. Other tables, figures and appendix results remain outside this extraction.")
