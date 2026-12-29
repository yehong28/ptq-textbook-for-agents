# ICLR | M3CeHnZKNC

table(
    8, "Table 1",
    [
        {"benchmark": "AIME","metric": "Accuracy","direction": "higher"},
        {"benchmark": "LiveCodeBench","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "Baseline","kv_bits": "16-16","model": "R1-Qwen-14B"}, "53.33 47.90"),
        ({"method": "KIVI","kv_bits": "2-2","model": "R1-Qwen-14B"}, "40.00 34.56"),
        ({"method": "PM-KVQ","kv_bits": "3.2-3.2","model": "R1-Qwen-14B"}, "43.33 41.97"),
        ({"method": "ThinKV (k=1024)","kv_bits": "3.5-3.5","model": "R1-Qwen-14B"}, "50.00 45.84"),
        ({"method": "Baseline","kv_bits": "16-16","model": "QwQ-32B"}, "73.33 55.45"),
        ({"method": "KIVI","kv_bits": "2-2","model": "QwQ-32B"}, "60.56 40.75"),
        ({"method": "PM-KVQ","kv_bits": "3.5-3.5","model": "QwQ-32B"}, "67.86 46.68"),
        ({"method": "ThinKV (k=1024)","kv_bits": "3.4-3.4","model": "QwQ-32B"}, "70.28 50.47"),
    ],
    protocol="pass@1",
)

table(
    8, "Table 2",
    [
        {"hardware": "A100","metric": "Batch size"},
        {"hardware": "A100","metric": "Throughput","unit": "tokens/s","direction": "higher"},
        {"hardware": "GH200","metric": "Batch size"},
        {"hardware": "GH200","metric": "Throughput","unit": "tokens/s","direction": "higher"},
    ],
    [
        ({"method": "FullKV","protocol": "Max batch"}, "13 297.5 19 453.9"),
        ({"method": "R-KV (seq)","protocol": "Max batch, 1024 tokens"}, "268 1450.5 350 2425.8"),
        ({"method": "R-KV (ovl)","protocol": "Max batch, 1024 tokens"}, "268 2320.9 350 4311.3"),
        ({"method": "ThinKV","protocol": "Max batch, 1024 tokens"}, "711 8412.2 938 10578.5"),
        ({"method": "R-KV (seq)","protocol": "Iso-batch, 1024 tokens"}, "256 1769.3 256 2489.8"),
        ({"method": "R-KV (ovl)","protocol": "Iso-batch, 1024 tokens"}, "256 3539.3 256 5318.7"),
        ({"method": "ThinKV w/o TBQ","protocol": "Iso-batch, 1024 tokens"}, "256 5298.4 256 8079.9"),
    ],
    model="R1-Llama-8B",
    benchmark="32K generation",
)

table(
    8, "Table 3",
    [
        {"metric": "Maximum batch size"},
        {"metric": "Throughput","unit": "tokens/s","direction": "higher"},
    ],
    [
        ({"method": "FullKV"}, "13 297.5"),
        ({"method": "ThinKV (2048 tokens)"}, "290 4688.4"),
    ],
    model="R1-Llama-8B",
    benchmark="32K generation",
    hardware="A100-80GB",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 8), Table 3 (p. 8). The throughput comparisons exclude memory ratios and the unlabelled accuracy task in Table 3. Component and time breakdowns are omitted. Other tables, figures and appendix results remain outside this extraction.")
