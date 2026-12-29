# FZvhlChEep  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"benchmark":"MC tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Non-MC tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"WikiText-2 and PTB","metric":"Average perplexity","direction":"lower"},
], [
    ({"method":"FP16"}, "63.85 49.26 8.36"),
],
    model="Llama-3-8B",
    calibration="C4",
    notes="Mean ± standard error over five seeds. For Task Fisher the PPL uses HellaSwag Fisher. Dashes indicate PPL of at least 1000.")

table(7, "Table 1", [
    {"format":"INT2","benchmark":"MC tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"format":"INT2","benchmark":"Non-MC tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"format":"INT2","benchmark":"WikiText-2 and PTB","metric":"Average perplexity","direction":"lower"},
    {"format":"INT3","benchmark":"MC tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"format":"INT3","benchmark":"Non-MC tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"format":"INT3","benchmark":"WikiText-2 and PTB","metric":"Average perplexity","direction":"lower"},
    {"format":"INT4","benchmark":"MC tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"format":"INT4","benchmark":"Non-MC tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"format":"INT4","benchmark":"WikiText-2 and PTB","metric":"Average perplexity","direction":"lower"},
], [
    ({"method":"AWQ"}, "32.52±0.00 0.00±0.00 – 59.91±0.00 36.68±0.00 11.24±0.00 63.27±0.00 46.33±0.00 8.85±0.00"),
    ({"method":"AWQ w/Task"}, "32.62±0.05 0.00±0.00 – 59.68±0.02 38.30±0.02 10.75±0.00 63.31±0.03 46.71±0.00 8.81±0.00"),
    ({"method":"AWQ w/Generic"}, "32.46±0.03 0.00±0.00 – 59.65±0.06 37.71±0.08 10.76±0.00 63.29±0.03 46.46±0.04 8.81±0.00"),
    ({"method":"GPTQ"}, "32.94±0.29 0.00±0.00 – 33.12±0.08 0.16±0.06 – 58.23±0.86 30.30±1.76 12.05±0.37"),
    ({"method":"GPTQ w/Task"}, "32.99±0.11 0.01±0.00 – 37.88±0.13 2.32±0.17 104.94±11.24 61.48±0.14 40.31±0.37 10.23±0.04"),
    ({"method":"GPTQ w/Generic"}, "32.90±0.19 0.00±0.00 – 38.14±0.17 2.02±0.23 109.34±12.70 61.57±0.07 39.69±0.34 10.23±0.04"),
    ({"method":"QuIP"}, "34.90±0.42 1.30±0.23 169.03±30.90 59.06±0.33 30.84±1.19 10.79±0.18 62.27±0.32 43.19±1.02 9.33±0.11"),
    ({"method":"QuIP w/Task"}, "35.33±0.18 1.65±0.12 103.29±4.41 60.00±0.27 34.27±0.71 10.39±0.09 62.55±0.14 42.16±0.72 9.15±0.03"),
    ({"method":"QuIP w/Generic"}, "35.52±0.17 1.83±0.20 112.58±8.14 59.65±0.30 32.33±1.14 10.39±0.05 62.75±0.14 43.25±0.63 9.16±0.04"),
    ({"method":"SliderQuant"}, "37.66±0.15 0.68±0.05 880.29±66.05 57.00±0.15 16.32±0.41 15.12±0.19 62.64±0.10 21.43±0.12 9.40±0.02"),
    ({"method":"SliderQuant w/Generic"}, "39.43±0.41 1.03±0.08 325.17±9.26 57.82±0.35 16.55±0.38 13.24±0.11 62.65±0.13 22.94±1.14 9.27±0.02"),
],
    model="Llama-3-8B",
    calibration="C4",
    notes="Mean ± standard error over five seeds. For Task Fisher the PPL uses HellaSwag Fisher. Dashes indicate PPL of at least 1000.")

table(8, "Table 2", [
    {"model":"Llama-3.2-1B"},
    {"model":"Llama-3.2-3B"},
    {"model":"Llama-3-8B"},
    {"model":"Qwen3-8B"},
    {"model":"Llama-3-70B"},
], [
    ({"method":"AWQ w/Generic","format":"INT2"}, "32.83±0.00 32.62±0.02 32.46±0.03 33.13±0.04 33.04±0.04"),
    ({"method":"GPTQ w/Generic","format":"INT2"}, "32.88±0.11 33.21±0.16 32.90±0.19 32.92±0.20 32.96±0.15"),
    ({"method":"QuIP w/Generic","format":"INT2"}, "33.93±0.16 35.17±0.19 35.52±0.17 35.27±0.68 37.18±0.59"),
    ({"method":"AWQ w/Generic","format":"INT3"}, "47.43±0.06 55.12±0.09 59.65±0.06 60.75±0.09 67.53±0.04"),
    ({"method":"GPTQ w/Generic","format":"INT3"}, "35.06±0.04 39.54±0.32 38.14±0.17 49.52±0.34 32.77±0.04"),
    ({"method":"QuIP w/Generic","format":"INT3"}, "48.32±0.27 55.50±0.22 59.65±0.30 49.37±3.14 45.82±2.55"),
    ({"method":"AWQ w/Generic","format":"INT4"}, "52.25±0.04 58.69±0.10 63.29±0.03 62.75±0.02 69.63±0.02"),
    ({"method":"GPTQ w/Generic","format":"INT4"}, "49.02±0.12 56.25±0.12 61.57±0.07 61.81±0.08 32.79±0.13"),
    ({"method":"QuIP w/Generic","format":"INT4"}, "51.31±0.11 58.42±0.07 62.75±0.14 54.72±2.15 48.43±2.54"),
],
    benchmark="MC tasks",
    metric="Average accuracy",
    unit="%",
    direction="higher",
    shots="0",
    notes="Mean ± standard error over five seeds.")

coverage("Tables 1 and 2 report zero-shot averages and perplexity for the Fisher controls and cross-model Generic Fisher accuracy. FP16 is shared across the integer blocks. Delta columns and per-task appendices are excluded.")
