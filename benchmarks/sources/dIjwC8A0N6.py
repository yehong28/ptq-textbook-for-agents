# dIjwC8A0N6  Under review as a conference paper at ICLR 2024

table(8, "Table 2", [
    {"benchmark":"ARC-c","metric":"Accuracy","unit":"%","direction":"higher","shots":"25"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher","shots":"10"},
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"5"},
    {"benchmark":"TruthfulQA-mc","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Four standard benchmarks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"LLaMA-2-7B","method":"Pre-trained"}, "53.1 78.6 46.9 38.8 54.4"),
    ({"model":"Vicuna-7B*","method":"Vicuna*"}, "53.6 77.3 49.4 51.5 58.0"),
    ({"model":"LLaMA-2-7B-QFT","method":"QFT"}, "52.9 76.7 48.8 51.1 57.4"),
    ({"model":"LLaMA-2-13B","method":"Pre-trained"}, "59.4 82.1 55.8 37.4 58.7"),
    ({"model":"Vicuna-13B*","method":"Vicuna*"}, "57.0 81.2 55.8 50.9 61.2"),
    ({"model":"LLaMA-2-13B-QFT","method":"QFT"}, "56.2 81.0 55.9 48.6 60.4"),
])

table(8, "Table 3", [
    {"metric":"Score","direction":"higher"},
], [
    ({"model":"GPT-3.5","method":"GPT-3.5"}, "7.94"),
    ({"model":"LLaMA-2-7B","method":"Pre-trained"}, "3.83"),
    ({"model":"Vicuna-7B*","method":"Vicuna*"}, "6.08"),
    ({"model":"LLaMA-2-7B-QFT","method":"QFT"}, "5.95"),
    ({"model":"LLaMA-2-13B","method":"Pre-trained"}, "4.69"),
    ({"model":"Vicuna-13B*","method":"Vicuna*"}, "6.46"),
    ({"model":"LLaMA-2-13B-QFT","method":"QFT"}, "6.27"),
],
    benchmark="MT-Bench",
    evaluator="GPT-4")

coverage("Tables 2 and 3 include pre-trained, Vicuna and QFT comparisons with task-specific shot counts and the separate GPT-4 evaluation. Optimizer memory from Table 1 is omitted.")
