# 2407.03211  How Does Quantization Affect Multilingual LLMs?

table(5, "Table 1", [
    {"benchmark":"mMMLU","metric":"Average score","direction":"higher"},
    {"benchmark":"MGSM","metric":"Average score","direction":"higher"},
    {"benchmark":"FLORES En→L2","metric":"Average score","direction":"higher"},
    {"benchmark":"FLORES L2→En","metric":"Average score","direction":"higher"},
    {"benchmark":"Language Confusion monolingual","metric":"Average score","direction":"higher"},
    {"benchmark":"Language Confusion cross-lingual","metric":"Average score","direction":"higher"},
], [
    ({"model":"Command R+ 103B","method":"FP16"}, "66.7 70.6 37.7 39.6 99.2 91.5"),
    ({"model":"Command R+ 103B","method":"W8"}, "66.7 69.9 37.7 39.6 99.2 91.2"),
    ({"model":"Command R+ 103B","method":"W8A8-sq"}, "66.3 69.5 37.8 39.1 99.2 91.5"),
    ({"model":"Command R+ 103B","method":"W8A8"}, "65.6 69.8 37.7 39.1 99.4 90.4"),
    ({"model":"Command R+ 103B","method":"W4-g"}, "65.7 68.6 37.8 39.4 99.2 90.5"),
    ({"model":"Command R+ 103B","method":"W4"}, "63.8 64.4 37.1 39.0 99.3 92.8"),
    ({"model":"Command R 35B","method":"FP16"}, "59.4 49.8 32.4 35.5 98.7 66.5"),
    ({"model":"Command R 35B","method":"W8"}, "59.3 49.4 32.3 35.4 98.8 66.3"),
    ({"model":"Command R 35B","method":"W8A8"}, "59.3 47.1 32.9 35.8 99.0 68.9"),
    ({"model":"Command R 35B","method":"W4-g"}, "58.2 43.3 31.7 35.3 98.3 67.1"),
],
    protocol="Per-dataset average across non-English languages")

table(5, "Table 2", [
    {"benchmark":"mMMLU","metric":"Average score","direction":"higher"},
    {"benchmark":"MGSM","metric":"Average score","direction":"higher"},
    {"benchmark":"FLORES En→L2","metric":"Average score","direction":"higher"},
    {"benchmark":"FLORES L2→En","metric":"Average score","direction":"higher"},
    {"benchmark":"Belebele","metric":"Average score","direction":"higher"},
    {"benchmark":"Unseen Tasks","metric":"Average score","direction":"higher"},
], [
    ({"model":"Aya 23 35B","method":"FP16"}, "58.2 51.2 37.8 42.9 77.6 70.8"),
    ({"model":"Aya 23 35B","method":"W8"}, "57.9 52.1 37.9 43.0 77.1 70.6"),
    ({"model":"Aya 23 35B","method":"W4"}, "56.6 48.1 37.2 42.4 73.0 70.5"),
    ({"model":"Aya 23 8B","method":"FP16"}, "48.2 34.7 34.8 39.5 64.8 67.6"),
    ({"model":"Aya 23 8B","method":"W8"}, "47.8 35.4 34.8 39.7 64.6 67.6"),
    ({"model":"Aya 23 8B","method":"W4"}, "46.7 32.1 34.1 39.1 59.3 67.5"),
],
    protocol="Per-dataset average across non-English languages")

coverage("Tables 1–2 include the absolute per-dataset averages. Relative changes, per-language panels and human evaluations are excluded.")
