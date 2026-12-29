# Q344 | REx: Data-Free Residual Quantization Error Expansion

table(
    8, "Table 2",
    [
        {"method": "original"},
        {"method": "reproduced"},
        {"method": "uniform [5]","weight_bits": "4","activation_bits": "8"},
        {"method": "log [41]","weight_bits": "4","activation_bits": "8"},
        {"method": "SQuant [19]","weight_bits": "4","activation_bits": "8"},
        {"method": "SPIQ [26]","weight_bits": "4","activation_bits": "8"},
        {"method": "REx","weight_bits": "4","activation_bits": "8"},
    ],
    [
        ({"benchmark": "GLUE CoLA","metric": "Reported score"}, "49.23 47.90 45.60 45.67 46.88 46.23 47.02"),
        ({"benchmark": "GLUE SST-2","metric": "Reported score"}, "91.97 92.32 91.81 91.53 91.09 91.01 91.88"),
        ({"benchmark": "GLUE QNLI","metric": "Reported score"}, "87.46 91.47 89.36 89.52 90.08 89.64 90.08"),
        ({"benchmark": "GLUE RTE","metric": "Reported score"}, "61.73 61.82 60.96 60.46 60.21 60.21 61.20"),
        ({"benchmark": "GLUE WNLI","metric": "Reported score"}, "45.07 43.76 39.06 42.19 42.56 42.12 42.63"),
        ({"benchmark": "GLUE MRPC","metric": "Reported score 1"}, "89.47 89.32 88.24 86.54 88.78 88.78 88.71"),
        ({"benchmark": "GLUE MRPC","metric": "Reported score 2"}, "85.29 85.41 84.49 82.69 85.24 85.06 85.12"),
        ({"benchmark": "GLUE STS-B","metric": "Reported score 1"}, "83.95 84.01 83.89 84.01 83.80 83.49 83.92"),
        ({"benchmark": "GLUE STS-B","metric": "Reported score 2"}, "83.70 83.87 83.85 83.81 83.65 83.47 83.85"),
        ({"benchmark": "GLUE QQP","metric": "Reported score 1"}, "88.40 90.77 89.56 90.30 90.34 90.30 90.50"),
        ({"benchmark": "GLUE QQP","metric": "Reported score 2"}, "84.31 84.65 83.65 84.04 84.32 84.21 84.35"),
        ({"benchmark": "GLUE MNLI","metric": "Reported score 1"}, "80.61 80.54 78.96 78.96 78.35 78.52 79.03"),
        ({"benchmark": "GLUE MNLI","metric": "Reported score 2"}, "81.08 80.71 79.13 79.71 79.56 79.86 79.96"),
    ],
    model="BERT",
    notes="Paired metrics preserve their printed order. The REx weights use 3 bits plus 33% sparse expansion.",
)

table(
    8, "Table 3",
    [
        {"method": "FP"},
        {"method": "DFQ [14]","weight_bits": "4","activation_bits": "16"},
        {"method": "DFQ [14] + REx","weight_bits": "4","activation_bits": "16"},
        {"method": "SQuant [19]","weight_bits": "4","activation_bits": "16"},
        {"method": "SQuant [19] + REx","weight_bits": "4","activation_bits": "16"},
        {"method": "PowerQuant [44]","weight_bits": "4","activation_bits": "16"},
        {"method": "PowerQuant [44] + REx","weight_bits": "4","activation_bits": "16"},
    ],
    [
        ({"benchmark": "HellaSwag"}, "52.43 49.25 50.14 49.23 50.21 51.29 50.98"),
        ({"benchmark": "OpenBookQA"}, "27.20 25.80 25.40 25.40 26.20 25.80 27.80"),
        ({"benchmark": "ARC-E"}, "61.91 59.93 61.91 59.97 61.95 60.82 60.52"),
        ({"benchmark": "ARC-C"}, "32.94 30.2 32.42 30.12 32.34 31.57 32.94"),
        ({"benchmark": "Winogrande"}, "65.04 64.56 64.72 64.48 64.88 64.88 65.04"),
        ({"benchmark": "PiQA"}, "76.88 75.84 76.17 75.84 76.30 75.90 76.93"),
        ({"benchmark": "BoolQ"}, "65.90 54.71 65.54 54.28 65.38 70.43 69.45"),
        ({"benchmark": "Average Score"}, "54.61 51.47 53.76 51.33 53.91 54.38 54.81"),
    ],
    model="OPT-13B",
    metric="Score",
    direction="higher",
)

coverage("Extracted Table 2 (p. 8), Table 3 (p. 8). Verified checked and unchecked REx columns against the PDF. Vision comparisons and analytical bounds are omitted. Other tables, figures and appendix results remain outside this extraction.")
