# AH7hbA7Zkk  Published as a conference paper at ICLR 2026

table(8, "Table 2", [
    {"metric":"FID","direction":"lower"},
    {"metric":"sFID","direction":"lower"},
    {"metric":"IS","direction":"higher"},
    {"metric":"Precision","direction":"higher"},
], [
    ({"method":"Reference","notes":"Speed 5x"}, "5.22 17.63 237.8 0.8056"),
    ({"method":"PTQ4DiT","notes":"Speed 10x"}, "5.45 19.50 250.68 0.7882"),
    ({"method":"Baseline","notes":"Speed 11.5x"}, "13.67 25.86 189.65 0.7124"),
    ({"method":"+ VC","notes":"Speed 12.1x"}, "9.65 22.34 210.35 0.7445"),
    ({"method":"+ TAP","notes":"Speed 12.3x"}, "8.34 21.65 220.67 0.7566"),
    ({"method":"+TAP +VC","notes":"Speed 12.7x"}, "5.43 19.52 250.68 0.7895"),
],
    model="DiT/XL-2",
    benchmark="ImageNet 256 × 256",
    protocol="50 timesteps")

table(9, "Table 5", [
    {"metric":"FID","direction":"lower"},
    {"metric":"sFID","direction":"lower"},
    {"metric":"IS","direction":"higher"},
    {"metric":"Precision","direction":"higher"},
], [
    ({"method":"DDPM (FP)"}, "5.22 17.63 237.8 0.8056"),
    ({"method":"QAT"}, "5.67 18.42 225.58 0.7565"),
    ({"method":"QAT + DeepCache"}, "8.95 23.23 200.15 0.7351"),
],
    model="DiT/XL-2",
    benchmark="ImageNet 256 × 256",
    protocol="50 timesteps")

coverage("Tables 2 and 5 include the 50-step ablation and QAT comparison. Table 1 panels are interleaved and contain a fused number. The threshold and clustering ablations are omitted.")
