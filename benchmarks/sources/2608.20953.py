# 2608.20953  Quantization-Aware Healing: A Practical Recipe for Recovering Compressed,

table(6, "Table 1", [
    {"benchmark":"GPQA Diamond","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"MMLU-Pro","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"AIME25","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"LiveCodeBench","metric":"Score","unit":"%","direction":"higher"},
], [
    ({"method":"DeepSpeed","training":"QAT, 8k context, 5000 steps"}, "65.15 69.45 76.67 66.79"),
    ({"method":"FSDP2","training":"QAT, 2k context, 2200 steps"}, "73.74 70.95 80.00 66.42"),
    ({"method":"Target (120B MXFP4)","training":"Released target"}, "69.0 78.0 80.0 66.0"),
],
    model="GPT-OSS 120B",
    format="MXFP4",
    notes="Best run per backend, eight DeepSpeed configurations and three FSDP2 configurations.")

coverage("Table 1 compares the two distributed training backends against the 120B target. The smaller student is shown in figures and the full run sweep is appendix Table 2.")
