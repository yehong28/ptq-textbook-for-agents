# ICLR | Pzd6dgwKKE

table(
    8, "Table 2",
    [
        {"split": "4K"},
        {"split": "8K"},
        {"split": "16K"},
        {"split": "32K"},
        {"split": "64K"},
        {"split": "128K"},
    ],
    [
        ({"method": "FullKV"}, "98.58 98.88 96.98 90.33 88.49 79.91"),
        ({"method": "SnapKV[33]"}, "89.48 84.75 80.43 75.82 72.77 62.85"),
        ({"method": "AdaKV[15]"}, "92.03 85.49 80.70 75.67 72.47 58.43"),
        ({"method": "ThinK[46]"}, "91.76 86.44 81.45 75.94 72.44 62.85"),
        ({"method": "Snap+Zip"}, "76.49 77.84 76.26 75.05 74.59 62.37"),
        ({"method": "RDKV"}, "98.62 98.61 95.65 88.28 80.07 66.95"),
    ],
    model="LLaMA-3.1-8B-Instruct",
    benchmark="RULER",
    metric="11-task average",
    direction="higher",
)

table(
    8, "Table 3",
    [
        {"benchmark": "InfiniteBench"},
    ],
    [
        ({"method": "FullKV"}, "45.38"),
        ({"method": "SnapKV[33]"}, "37.91"),
        ({"method": "AdaKV[15]"}, "38.06"),
        ({"method": "ThinK[46]"}, "36.73"),
        ({"method": "Snap+Zip"}, "37.76"),
        ({"method": "RDKV"}, "39.46"),
    ],
    model="LLaMA-3.1-8B-Instruct",
    metric="10-task average",
    direction="higher",
)

coverage("Extracted Table 2 (p. 8), Table 3 (p. 8). The 16-task LongBench grid has fragmented headers in this text extraction and remains untranscribed. Other tables, figures and appendix results remain outside this extraction.")
