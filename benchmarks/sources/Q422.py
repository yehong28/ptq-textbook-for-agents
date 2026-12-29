# Q422 | Towards Fully FP8 GEMM LLM Training at Scale

table(
    9, "Table 5",
    [
        {"benchmark": "Hellaswag"},
        {"benchmark": "ARC"},
        {"benchmark": "PIQA"},
        {"benchmark": "Average*"},
    ],
    [
        ({"model": "Llama 390M","method": "Llama 390M","format": "BF16","training": "50B tokens"}, "33.5 47.9 65.0 39.8"),
        ({"model": "Llama 390M","method": "FOG-max","format": "BF16","training": "50B tokens"}, "36.5 62.9 68.0 41.2"),
        ({"model": "Llama 390M","method": "FOG-max","format": "FP8DPA","training": "50B tokens"}, "36.3 62.5 68.2 40.8"),
        ({"model": "Llama 390M","method": "FOG-opt","format": "BF16","training": "50B tokens"}, "36.1 61.5 68.0 40.9"),
        ({"model": "Llama 390M","method": "FOG-opt","format": "FP8DPA","training": "50B tokens"}, "35.6 61.3 67.8 40.4"),
        ({"model": "Llama 390M","method": "FOG-flash","format": "BF16","training": "50B tokens"}, "35.9 61.5 68.1 40.5"),
        ({"model": "Llama 390M","method": "FOG-flash","format": "FP8DPA","training": "50B tokens"}, "35.2 60.4 68.2 40.3"),
        ({"model": "Llama 1.5B","method": "Llama 1.5B","format": "BF16","training": "125B tokens"}, "43.7 71.8 72.5 46.1"),
        ({"model": "Llama 1.5B","method": "FOG-max","format": "BF16","training": "125B tokens"}, "43.3 71.6 72.6 46.0"),
        ({"model": "Llama 1.5B","method": "FOG-max","format": "FP8DPA","training": "125B tokens"}, "43.4 73.0 73.3 47.1"),
        ({"model": "Llama 1.5B","method": "FOG-opt","format": "BF16","training": "125B tokens"}, "43.3 71.3 72.6 45.7"),
        ({"model": "Llama 1.5B","method": "FOG-opt","format": "FP8DPA","training": "125B tokens"}, "42.7 70.8 72.0 46.0"),
        ({"model": "Llama 1.5B","method": "FOG-flash","format": "BF16","training": "125B tokens"}, "42.8 70.9 72.2 45.7"),
        ({"model": "Llama 1.5B","method": "FOG-flash","format": "FP8DPA","training": "125B tokens"}, "41.9 69.4 72.0 44.9"),
    ],
    metric="Downstream score",
    direction="higher",
    protocol="BF16 inference",
    notes="Average* spans additional tasks in Appendix G.",
)

coverage("Extracted Table 5 (p. 9). Split the paired scores according to the Table 5 caption. Throughput studies remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
