# IjduZQK8gM  Published as a conference paper at ICLR 2025

table(9, "Table 3", [
    {"format":"Full"},
    {"format":"Coarse"},
    {"format":"Moderate"},
    {"format":"Fine"},
    {"format":"4-bit"},
], [
    ({"model":"GPT2 60M","method":"Vanilla"}, "31.88 43.53 34.87 32.15 68.5"),
    ({"model":"GPT2 60M","method":"OA + S1"}, "31.83 32.30 32.18 31.89 33.9"),
    ({"model":"GPT2 130M","method":"Vanilla"}, "22.89 46.49 28.31 23.07 679.9"),
    ({"model":"GPT2 130M","method":"OA + S1"}, "22.78 23.21 23.10 22.83 24.0"),
    ({"model":"GPT2 350M","method":"Vanilla"}, "16.37 52.49 19.92 16.50 118507.1"),
    ({"model":"GPT2 350M","method":"OA + S1"}, "16.31 16.50 16.46 16.33 17.1"),
    ({"model":"GPT2 1.4B","method":"Vanilla"}, "13.44 45.05 15.19 13.68 3577.7"),
    ({"model":"GPT2 1.4B","method":"OA + S1"}, "13.33 13.45 13.43 13.34 13.6"),
    ({"model":"Llama2 130M","method":"Vanilla"}, "17.39 43.61 24.46 17.69 21.5"),
    ({"model":"Llama2 130M","method":"OA + S1"}, "17.31 20.85 20.11 17.38 19.7"),
],
    benchmark="C4",
    metric="Perplexity",
    direction="lower",
    split="Validation en, 100000 samples")

coverage("Table 3 includes the absolute perplexities under each quantization setting for both training variants. Deltas, kurtosis, speed and architecture ablations are excluded.")
