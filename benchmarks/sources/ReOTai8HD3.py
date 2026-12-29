# ICLR | ReOTai8HD3

table(
    9, "Table 1",
    [
        {"split": "16K","metric": "Aggregate throughput"},
        {"split": "16K","metric": "Throughput per request"},
        {"split": "24K","metric": "Aggregate throughput"},
        {"split": "24K","metric": "Throughput per request"},
        {"split": "32K","metric": "Aggregate throughput"},
        {"split": "32K","metric": "Throughput per request"},
    ],
    [
        ({"method": "BF16"}, "163.9 13.66 158.8 13.23 146.6 12.22"),
        ({"method": "KIVI"}, "263.4 8.23 215.5 6.73 162.3 5.07"),
        ({"method": "DynamicKV"}, "236.6 7.89 193.7 6.46 153.5 5.12"),
    ],
    model="Qwen3.5-27B",
    benchmark="Long-context output throughput",
    direction="higher",
    hardware="A100-80GB",
    protocol="Maximum stable batch for 32K",
)

table(
    9, "Table 2",
    [
        {"benchmark": "AIME24"},
        {"benchmark": "AIME25"},
        {"benchmark": "MATH-500"},
        {"benchmark": "τ²-bench"},
        {"benchmark": "BFCL V4"},
    ],
    [
        ({"method": "BF16","protocol": "32K, KV size 100%"}, "43.33 46.67 57.2 31.00 56.00"),
        ({"method": "Uniform 4-bit","protocol": "32K, KV size 26.6%"}, "0.00 0.00 6.60 16.00 5.00"),
        ({"method": "π only","protocol": "32K, KV size 28.3%"}, "20.00 40.00 40.00 17.00 38.50"),
        ({"method": "d only","protocol": "32K, KV size 28.3%"}, "23.33 36.67 36.60 18.00 34.00"),
        ({"method": "πd, no residual refinement","protocol": "32K, KV size 28.3%"}, "26.67 46.67 51.20 20.00 44.50"),
        ({"method": "DynamicKV","protocol": "32K, KV size 28.3%"}, "30.00 56.67 61.00 22.00 55.50"),
    ],
    model="Qwen3-8B",
    metric="Task score",
    direction="higher",
)

table(
    9, "Table 3",
    [
        {"benchmark": "AIME 2025","metric": "Accuracy","direction": "higher"},
        {"benchmark": "MATH-500","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "π × d"}, "56.67 61.00"),
        ({"method": "Last-attention × d"}, "43.33 36.60"),
        ({"method": "Recency"}, "40.00 33.40"),
        ({"method": "Cumulative attention"}, "26.67 13.20"),
    ],
    model="Qwen3-8B",
    protocol="Same-budget ranking",
)

coverage("Extracted Table 1 (p. 9), Table 2 (p. 9), Table 3 (p. 9). The throughput model in Table 1 differs from the model used for the 32K ablations. Figure-only comparisons remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
