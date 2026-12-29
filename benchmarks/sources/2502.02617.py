# arXiv | 2502.02617

table(
    13, "Table 1",
    [
        {"split": "SQA"},
        {"split": "MQA"},
        {"split": "Sum"},
        {"split": "Few"},
        {"split": "Syn"},
        {"split": "Code"},
        {"split": "Average"},
    ],
    [
        ({"method": "Exact (16 bits)","kv_bits": "16"}, "45.71 45.32 26.69 68.62 59.25 46.17 48.63"),
        ({"method": "Snapkv"}, "38.23 42.61 19.07 64.65 59.60 43.28 44.57"),
        ({"method": "HeadKV"}, "39.45 42.69 19.77 68.07 59.48 42.60 45.34"),
        ({"method": "PyramidKV"}, "36.80 41.54 18.91 64.88 59.68 42.38 44.03"),
        ({"method": "StreamingLLM"}, "25.68 35.79 20.90 56.91 58.81 32.07 38.36"),
        ({"method": "KIVI"}, "43.38 37.81 27.44 68.60 58.67 44.29 46.70"),
        ({"method": "PolarQuant"}, "44.03 44.34 27.32 68.68 59.82 44.46 48.11"),
        ({"method": "PolarQuant-R (offline)"}, "44.71 44.72 26.43 68.58 60.08 45.20 48.29"),
        ({"method": "PolarQuant-R (online)"}, "45.45 45.13 26.42 68.54 59.57 45.13 48.37"),
    ],
    model="Llama-3.1-8B-Instruct",
    benchmark="LongBench",
    benchmark_version="V1",
    metric="Score",
    direction="higher",
    protocol="New query, key and value pairs during generation stay at 16 bits",
)

table(
    14, "Table 2",
    [
        {"metric": "Prefill time","direction": "lower"},
        {"metric": "Generation time","direction": "lower"},
    ],
    [
        ({"method": "Exact (16 bits)","kv_bits": "16"}, "2.934 38.374"),
        ({"method": "SnapKV"}, "3.438 34.053"),
        ({"method": "PyramidKV"}, "3.428 32.732"),
        ({"method": "HeadKV"}, "3.300 34.401"),
        ({"method": "KIVI"}, "3.590 49.564"),
        ({"method": "PolarQuant"}, "11.623 43.652"),
        ({"method": "PolarQuant-R (online)"}, "11.633 44.448"),
        ({"method": "PolarQuant-R (offline)"}, "3.364 44.097"),
    ],
    unit="s",
    model="Llama",
    benchmark="16,384 input tokens and 1,024 generated tokens",
)

coverage("Extracted Table 1 (p. 13), Table 2 (p. 14). The category columns precede the reported LongBench average. Section 5.4 names only the Llama family for the runtime trial. The accuracy curves are omitted. Other tables, figures and appendix results remain outside this extraction.")
