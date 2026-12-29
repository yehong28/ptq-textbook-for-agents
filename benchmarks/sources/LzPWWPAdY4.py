# LzPWWPAdY4  Published as a conference paper at ICLR 2024

table(7, "Table 3", [
    {"benchmark":"XSum","metric":"ROUGE-1","direction":"higher"},
    {"benchmark":"XSum","metric":"ROUGE-2","direction":"higher"},
    {"benchmark":"XSum","metric":"ROUGE-L","direction":"higher"},
    {"benchmark":"CNN/DailyMail","metric":"ROUGE-1","direction":"higher"},
    {"benchmark":"CNN/DailyMail","metric":"ROUGE-2","direction":"higher"},
    {"benchmark":"CNN/DailyMail","metric":"ROUGE-L","direction":"higher"},
], [
    ({"method":"Lead-3","format":"Full Precision"}, "16.30 1.60 11.95 40.42 17.62 36.67"),
    ({"method":"Full FT","format":"Full Precision"}, "45.14 22.27 37.25 44.16 21.28 40.90"),
    ({"method":"LoRA","format":"Full Precision","protocol":"Rank 8"}, "43.40 20.20 35.20 44.72 21.58 41.84"),
    ({"method":"LoRA","format":"Full Precision","protocol":"Rank 16"}, "43.95 20.72 35.68 45.03 21.84 42.15"),
    ({"method":"QLoRA","format":"NF4","protocol":"Rank 8"}, "42.91 19.72 34.82 43.10 20.22 40.06"),
    ({"method":"LoftQ","format":"NF4","protocol":"Rank 8"}, "44.08 20.72 35.89 43.81 20.95 40.84"),
    ({"method":"QLoRA","format":"NF4","protocol":"Rank 16"}, "43.29 20.05 35.15 43.42 20.62 40.44"),
    ({"method":"LoftQ","format":"NF4","protocol":"Rank 16"}, "44.51 21.14 36.18 43.96 21.06 40.96"),
    ({"method":"QLoRA","format":"Uniform 4-bit","protocol":"Rank 8"}, "41.84 18.71 33.74 - - -"),
    ({"method":"LoftQ","format":"Uniform 4-bit","protocol":"Rank 8"}, "43.86 20.51 35.69 43.73 20.91 40.77"),
    ({"method":"QLoRA","format":"Uniform 4-bit","protocol":"Rank 16"}, "42.45 19.36 34.38 43.00 20.19 40.02"),
    ({"method":"LoftQ","format":"Uniform 4-bit","protocol":"Rank 16"}, "44.29 20.90 36.00 43.87 20.99 40.92"),
],
    model="BART-large",
    notes="Median of five seeds. N.A. for nonconvergence is left blank.")

table(7, "Table 4", [
    {"benchmark":"XSum","metric":"ROUGE-1","direction":"higher"},
    {"benchmark":"XSum","metric":"ROUGE-2","direction":"higher"},
    {"benchmark":"XSum","metric":"ROUGE-L","direction":"higher"},
    {"benchmark":"CNN/DailyMail","metric":"ROUGE-1","direction":"higher"},
    {"benchmark":"CNN/DailyMail","metric":"ROUGE-2","direction":"higher"},
    {"benchmark":"CNN/DailyMail","metric":"ROUGE-L","direction":"higher"},
], [
    ({"method":"QLoRA","format":"NF2","protocol":"Rank 8"}, "- - - - - -"),
    ({"method":"LoftQ","format":"NF2","protocol":"Rank 8"}, "39.63 16.65 31.62 42.24 19.44 29.04"),
    ({"method":"QLoRA","format":"NF2","protocol":"Rank 16"}, "- - - - - -"),
    ({"method":"LoftQ","format":"NF2","protocol":"Rank 16"}, "40.81 17.85 32.80 42.52 19.81 39.51"),
],
    model="BART-large",
    notes="Median of five seeds. N.A. for nonconvergence is left blank.")

table(8, "Table 5", [
    {"model":"LLAMA-2-7b","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLAMA-2-7b","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"LLAMA-2-13b","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLAMA-2-13b","benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"LoRA","effective_bits":"16"}, "5.08 38.5 5.12 48.8"),
    ({"method":"QLoRA","effective_bits":"4","format":"NormalFloat"}, "5.70 38.2 5.22 48.8"),
    ({"method":"LoftQ","effective_bits":"4","format":"NormalFloat"}, "5.24 38.0 5.16 49.1"),
    ({"method":"QLoRA","effective_bits":"3","format":"NormalFloat","mixed_precision":"4-bit first 16 layers, then 2-bit"}, "5.73 32.1 5.22 40.7"),
    ({"method":"LoftQ","effective_bits":"3","format":"NormalFloat","mixed_precision":"4-bit first 16 layers, then 2-bit"}, "5.63 36.2 5.13 45.4"),
    ({"method":"QLoRA","effective_bits":"2.5","format":"NormalFloat","mixed_precision":"4-bit first 8 layers, then 2-bit"}, "- - 19.39 -"),
    ({"method":"LoftQ","effective_bits":"2.5","format":"NormalFloat","mixed_precision":"4-bit first 8 layers, then 2-bit"}, "5.78 31.1 5.22 41.1"),
    ({"method":"QLoRA","effective_bits":"2.25","format":"NormalFloat","mixed_precision":"4-bit first 4 layers, then 2-bit"}, "- - - -"),
    ({"method":"LoftQ","effective_bits":"2.25","format":"NormalFloat","mixed_precision":"4-bit first 4 layers, then 2-bit"}, "6.13 27.5 5.45 38.1"),
    ({"method":"QLoRA","effective_bits":"2","format":"NormalFloat"}, "- - - -"),
    ({"method":"LoftQ","effective_bits":"2","format":"NormalFloat"}, "7.85 26.5 7.69 33.4"),
],
    protocol="Rank 64, median over five seeds",
    notes="N.A. indicates nonconvergence.")

coverage("Tables 3–5 include BART summarization and Llama-2 perplexity and GSM8K. N.A. is represented as missing. DeBERTa development results and alternating-step analysis are not included.")
