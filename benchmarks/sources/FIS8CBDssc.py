# FIS8CBDssc  Under review as a conference paper at ICLR 2027

table(6, "Table 1", [
    {"model":"GPT-345M","benchmark":"OpenWebText","metric":"Training loss","direction":"lower"},
    {"model":"GPT-345M","benchmark":"OpenWebText","metric":"Validation loss","direction":"lower"},
    {"model":"Llama-500M","benchmark":"SlimPajama-6B","metric":"Training loss","direction":"lower"},
    {"model":"Llama-500M","benchmark":"SlimPajama-6B","metric":"Validation loss","direction":"lower"},
    {"model":"Llama-500M","benchmark":"SlimPajama-6B","metric":"End-to-end time","direction":"lower","unit":"days"},
], [
    ({"method":"AdamW (dense)"}, "2.80 2.76 2.10 2.30 2.47"),
    ({"method":"AdamS (dense)"}, "2.77 2.73 2.11 2.32 2.47"),
    ({"method":"SCAPE (d=0.1)"}, "2.77 2.73 2.13 2.30 1.59"),
    ({"method":"SCAPE (d=0.01)"}, "2.81 2.76 2.17 2.31 1.40"),
])

table(7, "Table 2", [
    {"model":"GPT-345M","benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"GPT-345M","benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"GPT-345M","benchmark":"LAMBADA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"GPT-345M","benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"GPT-345M","benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-500M","benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-500M","benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-500M","benchmark":"LAMBADA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-500M","benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama-500M","benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"AdamW (dense)"}, "48.82 30.63 39.57 64.91 53.12 48.86 34.70 38.60 67.30 57.65"),
    ({"method":"AdamS (dense)"}, "47.77 31.45 39.51 65.18 55.72 46.97 34.57 36.66 65.94 57.55"),
    ({"method":"SCAPE (d = 0.1)"}, "48.82 31.28 39.71 64.80 59.36 48.95 34.38 38.39 66.76 51.90"),
    ({"method":"SCAPE (d = 0.01)"}, "46.93 31.06 39.06 64.42 56.42 47.47 33.93 36.64 66.32 57.92"),
],
    shots="0")

coverage("Tables 1 and 2 cover final losses, Llama timing and zero-shot tasks for both pretrained models. Relative speedups and plotted convergence are excluded.")
