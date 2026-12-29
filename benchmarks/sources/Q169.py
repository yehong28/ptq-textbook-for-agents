# Q169  Rank-Aware Spectral Bounds on Attention Logits for Stable Low-Precision Training

table(9, "Table 5", [
    {"metric":"Training loss","direction":"lower"},
    {"metric":"Overflows","direction":"lower"},
    {"metric":"Utilization","unit":"%"},
    {"benchmark":"MMLU STEM","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Delayed"}, "0.0112 219 70.8 32.6"),
    ({"method":"Ours (conservative)"}, "0.0113 0 0.5 28.7"),
    ({"method":"Ours + auto-α"}, "0.0112 0 34.9 32.7"),
],
    benchmark="MMLU STEM",
    model="Llama-2-13B",
    training="10000 steps, 295 examples, 17 subjects")

coverage("Table 5 includes all downstream accuracy and training diagnostics. Spectral bounds and first-pass statistics are excluded.")
