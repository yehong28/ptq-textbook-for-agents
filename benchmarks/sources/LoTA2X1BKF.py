# LoTA2X1BKF  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"benchmark":"MT-Bench","metric":"Acceptance length","direction":"higher"},
    {"benchmark":"GSM8K","metric":"Acceptance length","direction":"higher"},
    {"benchmark":"ShareGPT","metric":"Acceptance length","direction":"higher"},
    {"benchmark":"HumanEval","metric":"Acceptance length","direction":"higher"},
    {"benchmark":"Four tasks","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"Four tasks","metric":"Recovery","direction":"higher","unit":"%"},
], [
    ({"method":"16-bit draft reference"}, "3.97 4.01 3.79 5.26 4.26 100.0"),
    ({"method":"Aligned PTQ"}, "3.53 3.52 3.40 4.43 3.72 87.4"),
    ({"method":"Range-only"}, "3.73 3.79 3.57 4.93 4.00 94.1"),
    ({"method":"FLASHLight"}, "3.85 3.96 3.70 5.12 4.16 97.7"),
],
    model="Llama-3.1-8B-Instruct + DFlash",
    protocol="Greedy T=0, W4A4 verifier. FLASHLight averaged over three training seeds.")

table(7, "Table 1", [
    {"benchmark":"Four tasks","metric":"Average acceptance length","direction":"higher"},
    {"benchmark":"Four tasks","metric":"Recovery","direction":"higher","unit":"%"},
], [
    ({"method":"16-bit draft reference"}, "4.88 100.0"),
    ({"method":"Aligned PTQ"}, "3.86 79.1"),
    ({"method":"Range-only"}, "4.61 94.5"),
    ({"method":"FLASHLight"}, "4.74 97.2"),
],
    model="Qwen3-4B + DSpark",
    protocol="Greedy T=0, W4A4 verifier. FLASHLight averaged over three training seeds.")

coverage("Table 1 includes both draft systems and all methods for average acceptance and recovery. Only DFlash has per-task entries here because the DSpark task columns are displaced in extracted text. Other measurements are omitted.")
