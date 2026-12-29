# ICLR | Mt7JawGQgl

table(
    7, "Table 1",
    [
        {"benchmark": "ARC-C"},
        {"benchmark": "ARC-E"},
        {"benchmark": "HellaSw."},
        {"benchmark": "PiQA"},
        {"benchmark": "MMLU"},
        {"benchmark": "mean"},
    ],
    [
        ({"method": "source (MXFP4, ceiling)","effective_bits": "4.25"}, "88.05 96.00 68.29 82.64 68.96 80.79"),
        ({"method": "HEPH (ours)","effective_bits": "3.04"}, "88.23 95.66 66.93 81.99 67.33 80.03"),
        ({"method": "QTIP 3inst","effective_bits": "3.02"}, "87.54 95.41 60.96 77.75 66.93 77.72"),
        ({"method": "QTIP quantlut sym","effective_bits": "3.03"}, "86.01 95.03 60.64 79.00 65.82 77.30"),
        ({"method": "QuIP# E8P12RVQ3B","effective_bits": "3.01"}, "83.11 93.86 62.11 73.78 63.37 75.25"),
    ],
    metric="Accuracy",
    direction="higher",
    model="gpt-oss-20b",
    shots="0",
    unit="%",
)

table(
    7, "Table 2",
    [
        {"benchmark": "ARC-C"},
        {"benchmark": "HellaSw."},
        {"benchmark": "MMLU"},
        {"benchmark": "mean (3-bench)"},
    ],
    [
        ({"method": "HEPH (ours)","effective_bits": "2.04"}, "80.80 31.56 59.63 57.33"),
        ({"method": "QTIP 3inst","effective_bits": "2.02"}, "71.16 31.94 54.09 52.40"),
        ({"method": "QTIP quantlut sym","effective_bits": "2.03"}, "72.27 35.70 52.03 53.33"),
        ({"method": "QuIP# E8P12","effective_bits": "2.01"}, "34.04 25.58 31.86 30.50"),
    ],
    metric="Accuracy",
    direction="higher",
    model="gpt-oss-20b",
    shots="0",
    unit="%",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 7). The approximately 2 bpw mean covers only three benchmarks. The approximately 3 bpw mean covers five. Decode throughput tables are omitted. Other tables, figures and appendix results remain outside this extraction.")
