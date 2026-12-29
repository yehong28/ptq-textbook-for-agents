# Q347 | Training Transformers with 4-bit Integers

table(
    7, "Table 1",
    [
        {"method": "FP", "notes": "Standard deviation 0.24 (printed as a subscript)."},
        {"method": "INT8", "notes": "Standard deviation 0.13 (printed as a subscript)."},
        {"method": "LSQ+LUQ", "notes": "Standard deviation 0.52 (printed as a subscript)."},
        {"method": "HQ+LSS", "notes": "Standard deviation 0.31 (printed as a subscript)."},
    ],
    [
        ({"model": "BERT-BASE","benchmark": "GLUE-DEV","metric": "AVG","training": "FT"}, "82.67 81.45 75.29 80.81"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP", "notes": "Standard deviation 0.42 (printed as a subscript)."},
        {"method": "INT8", "notes": "Standard deviation 0.24 (printed as a subscript)."},
        {"method": "LSQ+LUQ", "notes": "Standard deviation 2.47 (printed as a subscript)."},
        {"method": "HQ+LSS", "notes": "Standard deviation 0.58 (printed as a subscript)."},
    ],
    [
        ({"model": "BERT-LARGE","benchmark": "GLUE-DEV","metric": "AVG","training": "FT"}, "84.57 82.74 55.93 82.25"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP", "notes": "Standard deviation 0.30 (printed as a subscript)."},
        {"method": "INT8", "notes": "Standard deviation 0.20 (printed as a subscript)."},
        {"method": "LSQ+LUQ", "notes": "Standard deviation 0.31 (printed as a subscript)."},
        {"method": "HQ+LSS", "notes": "Standard deviation 0.25 (printed as a subscript)."},
    ],
    [
        ({"model": "BERT-BASE","benchmark": "SQUAD V1","metric": "F1","training": "FT"}, "88.32 88.42 85.75 87.60"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP", "notes": "Standard deviation 0.68 (printed as a subscript)."},
        {"method": "INT8", "notes": "Standard deviation 0.07 (printed as a subscript)."},
        {"method": "LSQ+LUQ", "notes": "Standard deviation 0.41 (printed as a subscript)."},
        {"method": "HQ+LSS", "notes": "Standard deviation 0.18 (printed as a subscript)."},
    ],
    [
        ({"model": "BERT-BASE","benchmark": "SQUAD V2","metric": "F1","training": "FT"}, "76.04 75.63 71.02 74.63"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP", "notes": "Standard deviation 0.38 (printed as a subscript)."},
        {"method": "INT8", "notes": "Standard deviation 0.58 (printed as a subscript)."},
        {"method": "LSQ+LUQ", "notes": "Standard deviation 0.30 (printed as a subscript)."},
        {"method": "HQ+LSS", "notes": "Standard deviation 0.77 (printed as a subscript)."},
    ],
    [
        ({"model": "BERT-BASE","benchmark": "ADVERSARIAL QA","metric": "F1","training": "FT"}, "40.99 40.17 31.85 38.70"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP", "notes": "Standard deviation 0.10 (printed as a subscript)."},
        {"method": "INT8", "notes": "Standard deviation 0.19 (printed as a subscript)."},
        {"method": "LSQ+LUQ", "notes": "Standard deviation 1.20 (printed as a subscript)."},
        {"method": "HQ+LSS", "notes": "Standard deviation 0.16 (printed as a subscript)."},
    ],
    [
        ({"model": "BERT-BASE","benchmark": "SWAG","metric": "ACC","training": "FT"}, "79.84 79.18 70.79 77.49"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP", "notes": "Standard deviation 0.08 (printed as a subscript)."},
        {"method": "INT8", "notes": "Standard deviation 0.14 (printed as a subscript)."},
        {"method": "LSQ+LUQ", "notes": "Standard deviation 0.39 (printed as a subscript)."},
        {"method": "HQ+LSS", "notes": "Standard deviation 0.48 (printed as a subscript)."},
    ],
    [
        ({"model": "BERT-BASE","benchmark": "CONLL","metric": "ACC","training": "FT"}, "93.38 93.13 87.63 91.90"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP"},
        {"method": "ULTRA LOW"},
        {"method": "LSQ+LUQ"},
        {"method": "HQ+LSS"},
    ],
    [
        ({"model": "TRANSFORMER-BASE","benchmark": "WMT","metric": "BLEU","training": "PT"}, "27.5 25.4 27.17 -"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP", "notes": "Standard deviation 0.03 (printed as a subscript)."},
        {"method": "INT8", "notes": "Standard deviation 0.02 (printed as a subscript)."},
        {"method": "LSQ+LUQ", "notes": "Standard deviation 0.10 (printed as a subscript)."},
        {"method": "HQ+LSS", "notes": "Standard deviation 0.05 (printed as a subscript)."},
    ],
    [
        ({"model": "VIT-B/32","benchmark": "CIFAR10","metric": "TOP1 ACC","training": "FT"}, "98.77 98.59 97.76 98.36"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP", "notes": "Standard deviation 0.11 (printed as a subscript)."},
        {"method": "INT8", "notes": "Standard deviation 0.07 (printed as a subscript)."},
        {"method": "LSQ+LUQ", "notes": "Standard deviation 0.085 (printed as a subscript)."},
        {"method": "HQ+LSS", "notes": "Standard deviation 0.06 (printed as a subscript)."},
    ],
    [
        ({"model": "VIT-B/32","benchmark": "CIFAR100","metric": "TOP1 ACC","training": "FT"}, "91.94 90.99 88.63 89.78"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP"},
        {"method": "INT8"},
        {"method": "LSQ+LUQ"},
        {"method": "HQ+LSS"},
    ],
    [
        ({"model": "VIT-B/32","benchmark": "IMAGENET1K","metric": "TOP1 ACC","training": "FT"}, "81.88 80.42 77.25 79.18"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP"},
        {"method": "INT8"},
        {"method": "LSQ+LUQ"},
        {"method": "HQ+LSS"},
    ],
    [
        ({"model": "TRANSFORMER-BASE","benchmark": "WMT","metric": "SACREBLEU","training": "PT"}, "26.5 - - 25.57"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP"},
        {"method": "INT8"},
        {"method": "LSQ+LUQ"},
        {"method": "HQ+LSS"},
    ],
    [
        ({"model": "VIT-L/32","benchmark": "CIFAR10","metric": "TOP1 ACC","training": "FT"}, "98.98 98.76 98.38 98.47"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP"},
        {"method": "INT8"},
        {"method": "LSQ+LUQ"},
        {"method": "HQ+LSS"},
    ],
    [
        ({"model": "VIT-L/32","benchmark": "CIFAR100","metric": "TOP1 ACC","training": "FT"}, "93.07 92.2 90.97 91.13"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP"},
        {"method": "INT8"},
        {"method": "LSQ+LUQ"},
        {"method": "HQ+LSS"},
    ],
    [
        ({"model": "VIT-L/32","benchmark": "IMAGENET1K","metric": "TOP1 ACC","training": "FT"}, "81.62 81.3 77.41 80.06"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP"},
        {"method": "INT8"},
        {"method": "LSQ+LUQ"},
        {"method": "HQ+LSS"},
    ],
    [
        ({"model": "VIT-L/16","benchmark": "IMAGENET1K","metric": "TOP1 ACC","training": "FT"}, "84.55 83.05 82.4 82.61"),
    ],
    direction="higher",
)

table(
    7, "Table 1",
    [
        {"method": "FP"},
        {"method": "INT8"},
        {"method": "LSQ+LUQ"},
        {"method": "HQ+LSS"},
    ],
    [
        ({"model": "DEIT-SMALL","benchmark": "IMAGENET1K","metric": "TOP1 ACC","training": "PT"}, "73.1 70.95 69.96 69.18"),
    ],
    direction="higher",
)

coverage("Extracted Table 1 (p. 7). Scores preserve the central values, with each subscript standard deviation in the corresponding note. The WMT BLEU comparison follows the caption's Ultra Low exception. Other tables, figures and appendix results remain outside this extraction.")
