# arXiv | 2611.35314

table(
    7, "Table 2",
    [
        {"metric": "Flagged cells","unit": "count out of 21"},
        {"metric": "Max |Δ|","unit": "VBench score ×100"},
    ],
    [
        ({"method": "SageAttention2++","protocol": "11 s, 946 prompts"}, "0 0.02"),
        ({"method": "SageAttention2++","protocol": "60 s, 128 prompts"}, "0 0.42"),
        ({"method": "SageAttention3∗","protocol": "11 s, 128 prompts"}, "10 5.0"),
        ({"method": "SageAttention3∗","protocol": "60 s, 32 prompts"}, "14 18.8"),
        ({"method": "ZenAttention","protocol": "11 s, 946 prompts"}, "0 0.03"),
        ({"method": "ZenAttention","protocol": "60 s, 128 prompts"}, "0 0.15"),
    ],
    model="Self-Forcing",
    benchmark="VBench",
    notes="Largest whole-video difference from bf16 over six continuous dimensions.",
)

table(
    8, "Table 4",
    [
        {"metric": "Subject consistency"},
        {"metric": "Background consistency"},
        {"metric": "Motion smoothness"},
        {"metric": "Dynamic degree"},
        {"metric": "Aesthetic quality"},
        {"metric": "Imaging quality"},
    ],
    [
        ({"method": "bf16","protocol": "32 prompts"}, "98.05 97.19 99.07 56.25 58.67 68.14"),
        ({"method": "perturbed","protocol": "32 prompts"}, "97.91 97.14 98.99 56.04 59.13 68.32"),
        ({"method": "SageAttention2++","protocol": "32 prompts"}, "98.01 97.22 99.03 50.62 58.06 67.98"),
        ({"method": "LongLive 2.0 NVFP4 cache","protocol": "32 prompts"}, "97.81 97.07 99.03 55.42 58.35 68.46"),
        ({"method": "ZenAttention","protocol": "32 prompts"}, "98.10 97.22 99.09 52.19 59.16 68.52"),
        ({"method": "bf16","protocol": "8 prompts"}, "97.97 97.38 99.25 50.42 60.87 69.11"),
        ({"method": "SageAttention3","protocol": "8 prompts"}, "97.50 97.08 99.21 45.42 59.77 65.82"),
    ],
    model="LongLive-2.0-5B",
    benchmark="VBench-Long",
    unit="Score ×100",
    direction="higher",
    notes="60-s videos from MovieGen prompts with bf16 weights. Perturbed denotes bf16 with 0.17% attention-output noise.",
)

coverage("Extracted Table 2 (p. 7), Table 4 (p. 8). VBench comparisons by duration and prompt count. Latent-detail changes and ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
