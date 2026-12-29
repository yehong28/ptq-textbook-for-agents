# 2311.16442  Fast and Efficient 2-bit LLM Inference on GPU:

table(7, "Table 1", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Piqa","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Hella.","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Wino.","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Arc-e","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Four tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"model":"Llama1-7b","method":"Baseline","effective_bits":"16"}, "5.68 79.2 76.2 69.9 72.8 75.1"),
    ({"model":"Llama1-7b","method":"APTQ[12]","effective_bits":"3.13"}, "6.76 74.5 68.3 65.3 57.9 66.5"),
    ({"model":"Llama1-7b","method":"Our","effective_bits":"2.84"}, "6.61 76.6 72.8 68.5 70.4 72.1"),
    ({"model":"Llama1-7b","method":"Our (0.2%)","effective_bits":"2.91"}, "6.56 76.8 73.8 68.7 71.0 72.6"),
    ({"model":"Llama1-13b","method":"Baseline","effective_bits":"16"}, "5.09 80.3 79.0 72.7 74.8 76.7"),
    ({"model":"Llama1-13b","method":"APTQ[12]","effective_bits":"3.13"}, "- 74.4 71.2 68.0 64.1 69.4"),
    ({"model":"Llama1-13b","method":"Our","effective_bits":"2.84"}, "5.92 79.2 76.9 71.6 72.7 75.1"),
    ({"model":"Llama1-13b","method":"Our (0.2%)","effective_bits":"2.91"}, "5.89 79.3 77.8 71.9 73.0 75.5"),
    ({"model":"Llama2-7b","method":"Baseline","effective_bits":"16"}, "5.47 78.5 56.7 67.2 69.3 67.9"),
    ({"model":"Llama2-7b","method":"GPTQ[10]","effective_bits":"3"}, "8.37 71.7 48.2 61.2 56.1 59.3"),
    ({"model":"Llama2-7b","method":"OmniQuant[36]","effective_bits":"3"}, "6.65 74.1 51.9 63.5 63.8 63.3"),
    ({"model":"Llama2-7b","method":"LLM-MQ[18]","effective_bits":"2.91"}, "- 76.5 53.2 65.0 65.8 65.1"),
    ({"model":"Llama2-7b","method":"Greenbit[13]","effective_bits":"2.91"}, "6.09 77.2 53.8 65.8 62.5 64.8"),
    ({"model":"Llama2-7b","method":"Our","effective_bits":"2.84"}, "6.62 75.9 51.3 66.4 66.9 65.1"),
    ({"model":"Llama2-7b","method":"Our (0.2%)","effective_bits":"2.91"}, "6.59 76.1 52.0 66.8 67.2 65.7"),
    ({"model":"Llama2-13b","method":"Baseline","effective_bits":"16"}, "4.88 78.3 59.7 69.6 73.3 70.2"),
    ({"model":"Llama2-13b","method":"GPTQ[10]","effective_bits":"3"}, "6.44 75.2 56.1 64.3 64.2 64.0"),
    ({"model":"Llama2-13b","method":"OmniQuant[36]","effective_bits":"3"}, "5.59 77.2 56.8 66.5 66.7 66.8"),
    ({"model":"Llama2-13b","method":"LLM-MQ[18]","effective_bits":"2.91"}, "- 77.6 56.9 68.0 72.6 68.8"),
    ({"model":"Llama2-13b","method":"Our","effective_bits":"2.84"}, "5.48 77.2 57.6 68.5 71.2 68.7"),
    ({"model":"Llama2-13b","method":"Our (0.2%)","effective_bits":"2.91"}, "5.37 77.8 58.8 68.6 71.3 69.1"),
    ({"model":"Llama3-8b","method":"Baseline","effective_bits":"16"}, "6.10 79.9 60.2 72.8 80.1 73.3"),
    ({"model":"Llama3-8b","method":"GPTQ[10]","effective_bits":"3"}, "13.03 60.8 41.8 60.9 38.8 50.6"),
    ({"model":"Llama3-8b","method":"Our","effective_bits":"2.84"}, "8.54 75.3 54.9 70.3 69.4 67.5"),
    ({"model":"Llama3-8b","method":"Our (0.2%)","effective_bits":"2.91"}, "8.46 76.8 55.4 70.5 70.3 68.3"),
    ({"model":"ChatGLM3-6b","method":"Baseline","effective_bits":"16"}, "- 70.8 49.4 61.3 51.1 58.2"),
    ({"model":"ChatGLM3-6b","method":"Our","effective_bits":"2.91"}, "- 66.7 44.7 59.4 48.5 54.8"),
])

table(7, "Table 2", [
    {"benchmark":"MNLI","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"STS-B","metric":"Reported score","unit":"%","direction":"higher"},
    {"benchmark":"MNLI and STS-B","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"BERT-base","method":"Baseline","effective_bits":"32"}, "84.9 89.7 87.3"),
    ({"model":"BERT-base","method":"GOBO[43]","effective_bits":"3.26"}, "83.8 88.3 86.1"),
    ({"model":"BERT-base","method":"Q-BERT[37]","effective_bits":"3.52"}, "81.8 - -"),
    ({"model":"BERT-base","method":"Our","effective_bits":"2.85"}, "84.2 88.7 86.5"),
])

coverage("Tables 1–2 include LLM and BERT performance with average bitwidths. Slash-only entries denote unreported scores. Compression ratios and system measurements are omitted.")
