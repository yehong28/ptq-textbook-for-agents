# Q428 | Quantization-Free Autoregressive Action Transformer

table(
    6, "Table 1",
    [
        {"model": "BeT","method": "BeT"},
        {"model": "DiffPolicy-C","method": "DiffPolicy-C"},
        {"model": "DiffPolicy-T","method": "DiffPolicy-T"},
        {"model": "VQ-BeT","method": "VQ-BeT"},
        {"model": "Q-FAT","method": "Q-FAT"},
    ],
    [
        ({"benchmark": "PushT","metric": "Final IoU"}, "0.39 0.73 0.74 0.78 0.80"),
        ({"benchmark": "Image PushT","metric": "Final IoU"}, "0.01 0.66 0.45 0.68 0.69"),
        ({"benchmark": "Kitchen","metric": "Goals out of 4"}, "3.07 2.62 3.44 3.66 3.84"),
        ({"benchmark": "Image Kitchen","metric": "Goals out of 4"}, "2.48 3.11 3.01 2.98 3.15"),
        ({"benchmark": "Multimodal Ant","metric": "Goals out of 4"}, "2.73 3.12 2.90 3.22 3.30"),
        ({"benchmark": "UR3 BlockPush","metric": "Goals out of 2"}, "1.59 1.83 1.82 1.84 1.99"),
        ({"benchmark": "BlockPush","metric": "Goals out of 2"}, "1.67 0.47 1.93 1.79 1.77"),
    ],
    protocol="Unconditional",
    direction="higher",
    notes="VQ-BeT is the vector-quantized comparator. Q-FAT uses variance down-scaling by 10⁻⁶.",
)

table(
    6, "Table 1",
    [
        {"model": "C-BeT","method": "C-BeT"},
        {"model": "C-BESO","method": "C-BESO"},
        {"model": "CFG-BESO","method": "CFG-BESO"},
        {"model": "VQ-BeT","method": "VQ-BeT"},
        {"model": "Q-FAT","method": "Q-FAT"},
    ],
    [
        ({"benchmark": "Cond. Kitchen","metric": "Goals out of 4"}, "0.15 3.75 3.47 3.78 3.78"),
        ({"benchmark": "Cond. UR3 BlockPush","metric": "Goals out of 2"}, "0.00 1.14 0.92 1.94 1.96"),
    ],
    protocol="Conditional",
    direction="higher",
    notes="VQ-BeT is the vector-quantized comparator. Q-FAT uses variance down-scaling by 10⁻⁶.",
)

coverage("Extracted Table 1 (p. 6). Task scores include VQ-BeT and the quantization-free policy. Timing breakdowns are omitted. Other tables, figures and appendix results remain outside this extraction.")
