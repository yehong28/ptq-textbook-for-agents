# ICLR | VseZJ6MGKd

table(
    8, "Table 2",
    [
        {"metric": "IS","direction": "higher"},
        {"metric": "FID","direction": "lower"},
        {"metric": "Precision","direction": "higher"},
        {"metric": "Recall","direction": "higher"},
    ],
    [
        ({"method": "MeanFlow","model": "SiT-L/2 MeanFlow","format": "FP32","protocol": "NFE 1"}, "246.58 3.86 81.67% 48.65%"),
        ({"method": "SA-PTQ","format": "8/8","weight_bits": "8","activation_bits": "8","protocol": "NFE 20","model": "SA-PTQ"}, "120.71 10.16 65.39% 56.97%"),
        ({"method": "MeanFlow-QAT","format": "8/8","weight_bits": "8","activation_bits": "8","protocol": "NFE 1","model": "SiT-L/2 MeanFlow"}, "210.72 4.99 75.37% 52.84%"),
        ({"method": "Endpoint-QAT","format": "8/8","weight_bits": "8","activation_bits": "8","protocol": "NFE 1","model": "SiT-L/2 MeanFlow"}, "237.61 4.05 80.59% 48.95%"),
        ({"method": "CM-QAT (ours)","format": "8/8","weight_bits": "8","activation_bits": "8","protocol": "NFE 1","model": "SiT-L/2 MeanFlow"}, "246.06 3.96 81.60% 49.18%"),
        ({"method": "EfficientDM","format": "4/8","weight_bits": "4","activation_bits": "8","protocol": "NFE 20","model": "EfficientDM"}, "132.70 9.91 71.05% 53.62%"),
        ({"method": "SA-QLoRA","format": "4/8","weight_bits": "4","activation_bits": "8","protocol": "NFE 20","model": "SA-QLoRA"}, "140.56 8.55 73.20% 54.49%"),
        ({"method": "MeanFlow-QAT","format": "4/8","weight_bits": "4","activation_bits": "8","protocol": "NFE 1","model": "SiT-L/2 MeanFlow"}, "196.24 6.05 73.68% 52.29%"),
        ({"method": "Endpoint-QAT","format": "4/8","weight_bits": "4","activation_bits": "8","protocol": "NFE 1","model": "SiT-L/2 MeanFlow"}, "228.50 4.82 79.18% 48.86%"),
        ({"method": "CM-QAT (ours)","format": "4/8","weight_bits": "4","activation_bits": "8","protocol": "NFE 1","model": "SiT-L/2 MeanFlow"}, "244.26 4.22 80.92% 48.59%"),
        ({"method": "EfficientDM","format": "4/4","weight_bits": "4","activation_bits": "4","protocol": "NFE 20","model": "EfficientDM"}, "225.20 17.28 60.33% 52.82%"),
        ({"method": "SA-QLoRA","format": "4/4","weight_bits": "4","activation_bits": "4","protocol": "NFE 20","model": "SA-QLoRA"}, "242.03 13.73 58.90% 55.38%"),
        ({"method": "MeanFlow-QAT","format": "4/4","weight_bits": "4","activation_bits": "4","protocol": "NFE 1","model": "SiT-L/2 MeanFlow"}, "1.96 366.84 0.03% 0.00%"),
        ({"method": "Endpoint-QAT","format": "4/4","weight_bits": "4","activation_bits": "4","protocol": "NFE 1","model": "SiT-L/2 MeanFlow"}, "96.22 29.07 51.89% 47.79%"),
        ({"method": "CM-QAT (ours)","format": "4/4","weight_bits": "4","activation_bits": "4","protocol": "NFE 1","model": "SiT-L/2 MeanFlow"}, "242.13 5.99 78.06% 43.84%"),
        ({"method": "Endpoint-QAT","format": "3/8","weight_bits": "3","activation_bits": "8","protocol": "NFE 1","model": "SiT-L/2 MeanFlow"}, "146.17 11.09 70.87% 43.14%"),
        ({"method": "CM-QAT (ours)","format": "3/8","weight_bits": "3","activation_bits": "8","protocol": "NFE 1","model": "SiT-L/2 MeanFlow"}, "250.77 5.04 82.11% 41.89%"),
    ],
    benchmark="ImageNet-256 × 256",
)

coverage("Extracted Table 2 (p. 8). The authors report implementing the MeanFlow-QAT, Endpoint-QAT and CM-QAT runs. Other quantized baselines are taken from SA-QLoRA. The unconditional FID panel, sizes and operation counts are omitted. Other tables, figures and appendix results remain outside this extraction.")
