# ICLR | Y0Ww5DnHS4

table(
    7, "Table 1",
    [
        {"metric": "Improper Tool Use or Setup","direction": "lower"},
        {"metric": "Loop Behavior","direction": "lower"},
        {"metric": "Insufficient Debugging","direction": "lower"},
        {"metric": "Incomplete Implementation","direction": "lower"},
        {"metric": "Insufficient Analysis","direction": "lower"},
        {"metric": "Other Agent Issue","direction": "lower"},
        {"metric": "Insufficient Testing","direction": "lower"},
        {"metric": "Did Not Follow Instruction","direction": "lower"},
        {"metric": "Misunderstood Intention","direction": "lower"},
        {"metric": "File Management Errors","direction": "lower"},
        {"metric": "Insufficient Clarification","direction": "lower"},
        {"metric": "Scope Creep","direction": "lower"},
        {"metric": "Risky Actions or Permission","direction": "lower"},
        {"metric": "Average bits","direction": "lower"},
        {"metric": "KV Cache per Case","unit": "GB","direction": "lower"},
        {"metric": "Resolved Rate","direction": "higher"},
    ],
    [
        ({"method": "BF16"}, "38% 15% 48% 42% 39% 6% 90% 21% 6% 95% 0% 0% 0% 16 6.24 42.2%"),
        ({"method": "TQ-3bit"}, "67% 41% 66% 57% 50% 15% 95% 24% 8% 96% 0% 0% 0% 3 1.56 38.8%"),
        ({"method": "TQ-Bd"}, "64% 40% 62% 52% 47% 13% 93% 24% 7% 97% 0% 0% 0% 4.1 2.25 39.4%"),
        ({"method": "KVTuner"}, "54% 31% 53% 47% 47% 16% 91% 23% 11% 99% 0% 0% 0% 3.35 1.45 39.0%"),
        ({"method": "CoopQ"}, "55% 33% 56% 51% 40% 12% 88% 17% 6% 91% 0% 0% 0% 3.35 1.48 40.0%"),
        ({"method": "AMQ"}, "57% 30% 52% 58% 53% 6% 96% 29% 3% 94% 0% 0% 0% 3.35 1.53 39.2%"),
        ({"method": "TQ-Mix"}, "43% 20% 48% 51% 46% 8% 93% 23% 5% 95% 0% 0% 0% 3.35 1.38 41.6%"),
    ],
    model="Qwen3-Coder-30B-A3B-Instruct",
    benchmark="SWE-bench Verified",
)

coverage("Extracted Table 1 (p. 7). The average bits are the printed precision allocations. Cross-model, static coding and robustness panels are omitted. Other tables, figures and appendix results remain outside this extraction.")
