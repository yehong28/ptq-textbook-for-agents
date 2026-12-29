# PAquDumY4i  Under review as a conference paper at ICLR 2027

table(6, "Table 1", [
    {},
], [
    ({"method":"Full Moses"}, "2.142"),
    ({"method":"No hybrid quant."}, "2.138"),
    ({"method":"No RMS clipping"}, "2.169"),
    ({"method":"No layerwise scaling"}, "2.216"),
    ({"method":"No momentum"}, "2.370"),
    ({"method":"NS = 3"}, "2.315"),
    ({"method":"NS = 2"}, "2.549"),
    ({"method":"No factored adapt."}, "4.240"),
    ({"method":"No orthogonalization"}, "4.930"),
],
    benchmark="The Pile",
    metric="Validation loss",
    direction="lower",
    model="GPT-3 1.3B",
    training="10K steps, 128K tokens per step, learning rate 2 × 10⁻⁴")

table(7, "Table 2", [
    {"model":"GPT-3 125M"},
    {"model":"GPT-3 350M"},
    {"model":"GPT-3 6.7B"},
], [
    ({"method":"Adam"}, "2.26 2.07 2.50"),
    ({"method":"Adafactor"}, "2.26 2.07 2.49"),
    ({"method":"Muon"}, "2.26 2.07 2.28"),
    ({"method":"Adam-8bit"}, "2.28 2.08 2.63"),
    ({"method":"Adam-4bit"}, "2.59 — 2.79"),
    ({"method":"GaLore"}, "2.36 2.20 2.46"),
    ({"method":"Apollo"}, "2.36 2.12 2.40"),
    ({"method":"Moses"}, "2.31 2.12 2.39"),
],
    benchmark="The Pile",
    metric="Validation loss",
    direction="lower",
    notes="Best validation loss over five learning rates. 20K steps at 125M, 60K at 350M and a 10K-step probe at 6.7B. A dash means no convergence.")

table(8, "Table 3", [
    {"benchmark":"ARC-Challenge","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"ARC-Easy","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"BoolQ","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"TruthfulQA","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"PIQA","metric":"Score","unit":"%","direction":"higher"},
    {"benchmark":"Seven tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Adam"}, "43.52 73.15 67.35 59.91 77.16 49.57 75.14 63.69"),
    ({"method":"Adafactor"}, "45.39 72.05 71.38 62.59 81.83 48.11 76.44 65.40"),
    ({"method":"Muon"}, "45.22 71.59 69.29 63.14 78.01 49.43 76.28 64.71"),
    ({"method":"Adam-8bit"}, "44.28 72.47 69.05 60.69 82.39 49.67 76.22 64.97"),
    ({"method":"Adam-4bit"}, "43.69 73.61 66.59 62.12 73.79 48.06 75.14 63.29"),
    ({"method":"Apollo"}, "41.64 69.57 68.77 61.01 80.76 50.63 75.79 64.02"),
    ({"method":"GaLore"}, "43.17 70.24 68.11 62.83 77.19 47.77 74.65 63.42"),
    ({"method":"Moses"}, "43.00 74.66 67.39 63.22 83.67 50.67 74.70 65.33"),
],
    model="LLaMA-3.1 8B",
    checkpoint="Base",
    training="Three epochs of Alpaca SFT")

coverage("Tables 1(b), 2 and 3 include component losses, best validation losses and seven-task SFT results. Hyperparameter, optimizer memory and system timing details are excluded.")
