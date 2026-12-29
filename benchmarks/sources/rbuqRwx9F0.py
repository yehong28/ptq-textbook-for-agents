# ICLR | rbuqRwx9F0

table(
    7, "Table 1",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "CLIP","direction": "higher"},
        {"metric": "PickScore","direction": "higher"},
        {"metric": "Aesthetic","direction": "higher"},
    ],
    [
        ({"method": "SDXL"}, "50.59 0.2665 19.98 5.662"),
        ({"method": "SEG"}, "25.67 0.2889 21.32 5.885"),
        ({"method": "LdG"}, "21.63 0.2915 21.34 5.862"),
    ],
    benchmark="MS-COCO",
    benchmark_version="2014",
    split="validation",
    model="SDXL",
    protocol="30K images",
)

table(
    9, "Table 2",
    [
        {"metric": "FID","direction": "lower"},
        {"metric": "CLIP","direction": "higher"},
        {"metric": "ImageReward","direction": "higher"},
        {"metric": "Aesthetic-v2","direction": "higher"},
        {"metric": "PickScore","direction": "higher"},
        {"metric": "HPSv2","direction": "higher"},
    ],
    [
        ({"method": "Unguided","format": "FP16"}, "52.903 0.5071 -1.035 5.282 19.971 0.1761"),
        ({"method": "Unguided","format": "INT4"}, "80.127 0.4782 -1.422 4.904 19.368 0.1535"),
        ({"method": "SEG","format": "INT4"}, "27.308 0.5814 -0.215 5.574 21.087 0.2404"),
        ({"method": "LdG","format": "INT4"}, "23.888 0.6050 0.176 5.719 21.721 0.2703"),
    ],
    benchmark="SDXL generation quality",
    model="SDXL",
    protocol="10K samples",
    notes="Quanto for INT4. The 10K generation panel does not restate a dataset.",
)

coverage("Extracted Table 1 (p. 7), Table 2 (p. 9). Guidance comparisons on SDXL in two separate sample regimes. Pairwise preferences in prose are omitted. Other tables, figures and appendix results remain outside this extraction.")
