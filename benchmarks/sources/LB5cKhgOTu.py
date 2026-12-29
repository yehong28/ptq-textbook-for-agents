# LB5cKhgOTu  Published as a conference paper at ICLR 2025

table(8, "Table 1", [
    {"benchmark":"GLUE MNLI","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GLUE QNLI","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GLUE RTE","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GLUE SST","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GLUE MRPC","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GLUE CoLA","metric":"Matt","direction":"higher"},
    {"benchmark":"GLUE QQP","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"GLUE STSB","metric":"Pearson correlation","direction":"higher"},
    {"benchmark":"GLUE STSB","metric":"Spearman correlation","direction":"higher"},
    {"benchmark":"GLUE","metric":"Average","direction":"higher"},
], [
    ({"method":"Full FT","weight_bits":"16"}, "87.61 92.95 73.16 94.88 92.15 60.41 91.61 90.44 90.25 85.38"),
    ({"method":"LoRA","weight_bits":"16","protocol":"Rank 8"}, "87.85 92.84 69.55 94.46 89.99 57.52 89.83 89.92 89.83 84.00"),
    ({"method":"QLoRA","weight_bits":"4.25","protocol":"Rank 8"}, "87.21 92.32 63.90 94.08 88.24 56.08 90.55 89.59 89.56 82.75"),
    ({"method":"LoftQ (5-iter)","weight_bits":"4.25","protocol":"Rank 8"}, "87.27 92.48 67.13 94.38 88.24 54.59 90.51 88.75 88.79 82.92"),
    ({"method":"QERA-approx","weight_bits":"4.25","protocol":"Rank 8"}, "87.28 92.45 70.40 94.38 88.97 55.99 90.39 89.83 89.72 83.71"),
    ({"method":"QLoRA","weight_bits":"3.25","protocol":"Rank 8"}, "84.87 89.58 53.67 91.02 73.94 3.12 89.31 84.80 84.38 71.29"),
    ({"method":"LoftQ (5-iter)","weight_bits":"3.25","protocol":"Rank 8"}, "85.24 89.65 58.24 92.05 75.82 11.00 88.93 85.55 85.27 73.31"),
    ({"method":"QERA-approx","weight_bits":"3.25","protocol":"Rank 8"}, "85.58 90.74 58.48 92.59 82.19 32.98 89.41 87.43 87.08 77.43"),
    ({"method":"QLoRA","weight_bits":"2.50","protocol":"Rank 64"}, "77.87 85.26 54.15 90.02 71.00 0 87.93 74.72 75.31 67.62"),
    ({"method":"LoftQ (5-iter)","weight_bits":"2.50","protocol":"Rank 64"}, "80.15 87.65 52.95 90.94 74.35 3.43 89.17 82.76 82.90 70.18"),
    ({"method":"QERA-exact","weight_bits":"2.50","protocol":"Rank 64"}, "84.64 90.05 58.48 92.32 84.72 26.43 89.69 86.48 86.40 76.23"),
],
    model="RoBERTa-base")

table(8, "Table 2", [
    {"model":"LLaMA-2-7B","benchmark":"SlimPajama","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2-7B","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"LLaMA-3.1-8B","benchmark":"SlimPajama","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3.1-8B","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"LoRA","weight_bits":"16"}, "6.17 39.40 8.07 55.72"),
    ({"method":"QLoRA","weight_bits":"4.25"}, "6.44 30.71 8.70 54.81"),
    ({"method":"LoftQ (5-iter)","weight_bits":"4.25"}, "6.39 28.58 8.73 54.23"),
    ({"method":"QERA-approx","weight_bits":"4.25"}, "6.33 32.26 8.68 55.24"),
    ({"method":"QLoRA","weight_bits":"2.25"}, "53.95 12.79 71.90 5.08"),
    ({"method":"LoftQ (5-iter)","weight_bits":"2.25"}, "12.30 18.37 27.16 13.72"),
    ({"method":"QERA-approx","weight_bits":"2.25"}, "10.56 18.78 20.07 19.41"),
])

table(9, "Table 3", [
    {"model":"TinyLlama 1.1B"},
    {"model":"Gemma-2 2B"},
    {"model":"Phi-3.5 3.8B"},
    {"model":"LLaMA-2 7B"},
    {"model":"LLaMA-2 13B"},
    {"model":"LLaMA-3.1 8B"},
    {"model":"LLaMA-3.1 80B"},
], [
    ({"method":"BF16"}, "13.98 13.08 11.50 8.71 7.68 7.55 3.06"),
    ({"method":"HQQ","weight_bits":"4.25"}, "15.02 14.29 14.63 9.59 8.27 8.72 3.97"),
    ({"method":"w-only","weight_bits":"4.25"}, "19.40 16.23 14.16 9.45 8.06 8.78 4.55"),
    ({"method":"ZeroQuant-V2","weight_bits":"4.25"}, "18.03 15.71 14.09 9.42 8.07 8.83 4.48"),
    ({"method":"LQER","weight_bits":"4.25"}, "16.23 14.55 12.88 9.22 7.96 8.45 4.10"),
    ({"method":"QERA-approx","weight_bits":"4.25"}, "15.66 14.60 12.81 9.17 7.95 8.45 4.10"),
    ({"method":"QERA-exact","weight_bits":"4.25"}, "16.16 14.12 12.30 9.12 7.93 8.33 3.82"),
    ({"method":"w-only","weight_bits":"3.25"}, "32.82 41.13 47.78 13.32 10.24 18.96 16.46"),
    ({"method":"ZeroQuant-V2","weight_bits":"3.25"}, "27.80 33.56 42.64 13.00 10.03 19.29 10.12"),
    ({"method":"LQER","weight_bits":"3.25"}, "20.60 21.99 18.27 14.00 9.09 11.86 7.05"),
    ({"method":"QERA-approx","weight_bits":"3.25"}, "20.43 21.93 17.99 10.99 9.04 11.73 6.99"),
    ({"method":"QERA-exact","weight_bits":"3.25"}, "19.51 19.97 20.37 10.67 8.97 11.39 6.68"),
],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower")

table(10, "Table 4", [
    {"model":"TinyLlama 1.1B"},
    {"model":"Gemma-2 2B"},
    {"model":"Phi-3.5 3.8B"},
    {"model":"LLaMA-2 7B"},
    {"model":"LLaMA-2 13B"},
    {"model":"LLaMA-3.1 8B"},
    {"model":"LLaMA-3.1 80B"},
], [
    ({"method":"BF16"}, "40.59 53.96 66.91 49.61 55.74 63.88 72.05"),
    ({"method":"HQQ","weight_bits":"4.25"}, "40.35 52.54 59.17 48.26 54.53 62.59 71.31"),
    ({"method":"w-only","weight_bits":"4.25"}, "36.56 48.33 64.52 47.62 55.12 61.53 68.46"),
    ({"method":"ZeroQuant-V2","weight_bits":"4.25"}, "37.26 48.24 64.44 47.43 55.15 61.70 68.45"),
    ({"method":"LQER","weight_bits":"4.25"}, "40.45 49.77 64.46 48.47 55.40 61.75 70.94"),
    ({"method":"QERA-approx","weight_bits":"4.25"}, "40.02 49.29 64.53 48.52 55.20 61.68 70.80"),
    ({"method":"QERA-exact","weight_bits":"4.25"}, "40.36 51.73 65.08 48.91 55.42 62.05 71.42"),
],
    benchmark="Six downstream tasks",
    metric="Average accuracy",
    unit="%",
    direction="higher")

coverage("Tables 1–4 include GLUE, fine-tuning scores, perplexity and six-task accuracy. The last LLaMA-3.1 column is labelled 80B in the extracted headers. Relative deltas, plots and supplementary results are omitted.")
