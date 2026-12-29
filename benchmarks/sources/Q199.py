# Q199  AGoQ: Activation and Gradient Quantization for Memory-Efficient Distributed Training of LLMs

table(7, "Table 2", [
    {"method":"Megatron-LM","metric":"Recomputed transformer layers"},
    {"method":"Megatron-LM","metric":"Time","direction":"lower","unit":"ms"},
    {"method":"ZeRO-1","metric":"Recomputed transformer layers"},
    {"method":"ZeRO-1","metric":"Time","direction":"lower","unit":"ms"},
    {"method":"AGoQ","metric":"Recomputed transformer layers"},
    {"method":"AGoQ","metric":"Time","direction":"lower","unit":"ms"},
], [
    ({"protocol":"Sequence length 32K"}, "3 37635 2 37038 0 36568"),
    ({"protocol":"Sequence length 40K"}, "4 51922 4 51418 0 45590"),
    ({"protocol":"Sequence length 48K"}, "6 67932 6 67928 0 57047"),
    ({"protocol":"Sequence length 56K"}, "8 88200 8 86601 0 69544"),
    ({"protocol":"Sequence length 64K"}, "8 104444 8 103706 0 82519"),
    ({"protocol":"Sequence length 72K"}, "10 128085 10 128152 0 97615"),
    ({"protocol":"Sequence length 80K"}, "10 149667 10 149288 0 111422"),
],
    benchmark="End-to-end training",
    model="LLaMA2-13B",
    hardware="64 GPUs",
    training="Mini-batch 1, global batch 16, PP=4, TP=8")

coverage("Table 2 includes all sequence lengths and methods. Memory, communication timing and throughput tables are omitted.")
