# ICLR | v5Z8GhEgnv

table(
    5, "Table 1",
    [
        {"benchmark": "FLEURS","metric": "BLEU","evaluator": "SacreBLEU 2.5.1"},
        {"benchmark": "FLEURS","metric": "chrF","evaluator": "SacreBLEU 2.5.1"},
        {"benchmark": "RAVDESS","metric": "Exact-match accuracy","direction": "higher","unit": "%","protocol": "Canonical labels"},
    ],
    [
        ({"method": "FP16"}, "20.36 49.73 70.12"),
        ({"method": "Translation-selected, 6 bit"}, "20.22 49.60 66.41"),
        ({"method": "Translation-selected, 7 bit"}, "20.33 49.68 68.95"),
    ],
    model="Qwen2-Audio-7B-Instruct",
    checkpoint="0a095220c30b",
    direction="higher",
    notes="Separate generation runs using the same serialized allocation.",
)

coverage("Extracted Table 1 (p. 5). Complete rerun comparison. Paired differences and actor-level accuracy are omitted. Other tables, figures and appendix results remain outside this extraction.")
