# LFTfgeBVb3  Under review as a conference paper at ICLR 2027

table(9, "Table 1", [
    {"benchmark":"MATH-500","metric":"Accuracy avg@8","unit":"%","direction":"higher"},
    {"benchmark":"OlympiadBench","metric":"Accuracy avg@8","unit":"%","direction":"higher"},
    {"benchmark":"MinervaMath","metric":"Accuracy avg@8","unit":"%","direction":"higher"},
    {"benchmark":"AIME24","metric":"Accuracy avg@32","unit":"%","direction":"higher"},
    {"benchmark":"AIME25","metric":"Accuracy avg@32","unit":"%","direction":"higher"},
    {"benchmark":"AMC23","metric":"Accuracy avg@32","unit":"%","direction":"higher"},
    {"benchmark":"Six math tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"Qwen3-8B-Base","method":"BF16","checkpoint":"Iteration 400"}, "88.2±0.6 56.3±0.2 51.9±0.4 29.5±1.9 20.7±0.4 67.9±1.2 52.4±0.5"),
    ({"model":"Qwen3-8B-Base","method":"KV8","checkpoint":"Iteration 400"}, "87.6±0.4 56.6±0.4 52.0±0.6 29.4±0.6 21.3±0.5 69.9±1.1 52.8±0.4"),
    ({"model":"Qwen3-8B-Base","method":"KV4","checkpoint":"Iteration 400"}, "82.9±0.2 50.1±0.2 51.2±0.8 18.5±0.7 15.6±0.3 68.4±1.4 47.8±0.1"),
    ({"model":"Qwen3-8B-Base","method":"KV4-RL","checkpoint":"Iteration 400"}, "87.7±0.3 56.8±0.4 51.8±1.4 29.7±0.6 22.1±0.7 68.9±1.1 52.8±0.1"),
    ({"model":"Qwen3-4B-Base","method":"BF16","checkpoint":"Iteration 600"}, "83.0±0.2 50.1±0.2 48.0±0.7 19.1±0.2 16.5±0.4 65.2±1.0 47.0±0.1"),
    ({"model":"Qwen3-4B-Base","method":"KV8","checkpoint":"Iteration 600"}, "82.5±0.1 49.2±0.5 46.9±0.5 18.2±0.6 16.8±1.0 66.2±0.3 46.6±0.3"),
    ({"model":"Qwen3-4B-Base","method":"KV4","checkpoint":"Iteration 600"}, "81.7±0.5 49.1±0.5 48.0±0.7 16.8±0.4 14.1±0.4 67.6±1.3 46.2±0.0"),
    ({"model":"Qwen3-4B-Base","method":"KV4-RL","checkpoint":"Iteration 600"}, "82.4±0.3 48.8±0.0 49.1±0.7 18.2±0.9 13.6±0.1 67.5±0.7 46.6±0.3"),
],
    protocol="Rollout methods compared under BF16 evaluation. Standard deviations over three evaluation seeds.")

coverage("Table 1 includes each rollout setting, task, reported mean and standard deviation for both Qwen3 models. Training curves and diagnostics are excluded.")
