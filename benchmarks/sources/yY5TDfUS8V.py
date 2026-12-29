# ICLR | yY5TDfUS8V

table(
    8, "Table 1",
    [
        {"method": "BRECQ"},
        {"method": "Adalog"},
        {"method": "FIMA-Q"},
        {"method": "PTQ4VM"},
        {"method": "Ours"},
        {"method": "GT"},
    ],
    [
        ({"model": "DeiT-Tiny"}, "55.4 59.2 58.1 68.8 76.2 84.2"),
        ({"model": "DeiT-Small"}, "53.1 57.0 60.5 62.3 79.1 85.0"),
        ({"model": "DeiT-Base"}, "62.5 61.6 66.8 67.2 83.5 88.8"),
        ({"model": "ViT-Small"}, "59.7 62.9 68.0 69.0 84.2 91.3"),
        ({"model": "ViT-Base"}, "60.8 63.5 67.7 67.0 84.9 93.7"),
        ({"model": "Swin-Small"}, "59.8 58.5 70.0 73.6 84.1 91.8"),
        ({"model": "Swin-Base"}, "55.2 60.6 67.4 69.3 85.5 93.2"),
        ({"model": "LSDA"}, "56.6 61.0 64.7 68.4 86.8 94.3"),
        ({"model": "NPR"}, "53.9 59.9 63.8 71.0 84.4 92.1"),
        ({"model": "UCF"}, "47.1 52.9 56.7 64.3 85.1 91.2"),
        ({"model": "Wavelet"}, "47.8 52.6 57.9 67.9 85.7 92.0"),
        ({"model": "Average"}, "55.63 59.06 63.78 68.07 83.59 90.69"),
    ],
    metric="Detection AUC",
    direction="higher",
    unit="%",
    benchmark="DFD",
    split="test",
    training="FF++",
)

table(
    8, "Table 2",
    [
        {"model": "DeiT","benchmark": "DFD"},
        {"model": "ViT","benchmark": "DFD"},
        {"model": "Swin","benchmark": "DFD"},
        {"model": "DeiT","benchmark": "CDF-v1"},
        {"model": "ViT","benchmark": "CDF-v1"},
        {"model": "Swin","benchmark": "CDF-v1"},
        {"model": "DeiT","benchmark": "DFDC"},
        {"model": "ViT","benchmark": "DFDC"},
        {"model": "Swin","benchmark": "DFDC"},
    ],
    [
        ({"method": "GT"}, "88.8 93.7 93.2 87.1 89.6 91.7 75.6 77.8 77.4"),
        ({"method": "ADD"}, "51.8 51.5 51.0 50.0 50.2 51.0 39.2 39.8 40.0"),
        ({"method": "X-Pruner"}, "62.1 63.5 65.0 69.9 71.0 71.5 53.1 54.0 54.1"),
        ({"method": "GAC-FAS"}, "52.8 53.1 53.3 47.0 51.9 53.1 42.1 46.0 43.5"),
        ({"method": "One-bit"}, "55.6 57.2 55.5 52.1 51.5 51.7 44.5 45.2 45.7"),
        ({"method": "DIVPrune"}, "69.3 71.2 70.5 73.0 73.5 75.0 58.2 55.7 60.1"),
        ({"method": "Vit-linearizer"}, "58.2 57.6 59.0 55.5 53.1 51.6 43.5 45.0 44.4"),
        ({"method": "Ours"}, "83.5 84.9 85.5 80.4 83.0 83.1 66.6 69.8 68.5"),
    ],
    metric="Detection AUC",
    direction="higher",
    unit="%",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 8). Cross-dataset detection scores with GT controls. Storage, compression rates, parenthetical differences and design ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
