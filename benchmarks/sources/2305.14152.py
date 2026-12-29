# 2305.14152  Memory-Efficient Fine-Tuning of Compressed Large

table(7, "Table 3", [
    {"model":"GPT-Neo 2.7B"},
    {"model":"GPT-J 6B"},
    {"model":"LLaMA 7B"},
    {"model":"LLaMA 13B"},
    {"model":"LLaMA 30B"},
    {"model":"LLaMA 65B"},
], [
    ({"method":"LoRA","weight_bits":"16","benchmark":"Wikitext2","metric":"Perplexity","direction":"lower"}, "10.63 8.50 5.53 5.06 4.06 3.82"),
    ({"method":"LoRA+OPTQ","weight_bits":"4","benchmark":"Wikitext2","metric":"Perplexity","direction":"lower"}, "12.09 8.91 7.13 5.31 4.39 4.10"),
    ({"method":"PEQA (Ours)","weight_bits":"4","benchmark":"Wikitext2","metric":"Perplexity","direction":"lower"}, "11.38 8.84 5.84 5.30 4.36 4.02"),
    ({"method":"LoRA+OPTQ","weight_bits":"3","benchmark":"Wikitext2","metric":"Perplexity","direction":"lower"}, "21.93 11.22 19.47 7.33 5.94 5.32"),
    ({"method":"PEQA (Ours)","weight_bits":"3","benchmark":"Wikitext2","metric":"Perplexity","direction":"lower"}, "12.54 9.36 6.19 5.54 4.58 4.27"),
    ({"method":"LoRA","weight_bits":"16","benchmark":"PTB","metric":"Perplexity","direction":"lower"}, "15.92 12.92 9.14 8.52 7.21 7.11"),
    ({"method":"LoRA+OPTQ","weight_bits":"4","benchmark":"PTB","metric":"Perplexity","direction":"lower"}, "18.83 13.46 11.22 8.83 7.55 7.46"),
    ({"method":"PEQA (Ours)","weight_bits":"4","benchmark":"PTB","metric":"Perplexity","direction":"lower"}, "16.55 13.30 9.69 8.64 7.68 7.36"),
],
    protocol="LoRA QV4. Per-channel weight quantization without grouping.")

table(9, "Table 6", [
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"HellaSwag","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-C","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-E","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"OBQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Five tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"LLaMA 7B","method":"LLaMA","shots":"0"}, "77.3 73.0 41.4 52.5 42.4 57.3"),
    ({"model":"LLaMA 13B","method":"LLaMA","shots":"0"}, "79.1 76.2 44.5 59.9 42.2 60.4"),
    ({"model":"LLaMA 30B","method":"LLaMA","shots":"0"}, "80.1 79.2 45.5 58.9 42.0 61.1"),
    ({"model":"LLaMA 7B","method":"LoRA QKVO16","shots":"0"}, "78.6 73.3 43.7 55.8 43.0 58.9"),
    ({"model":"LLaMA 13B","method":"LoRA QKVO16","shots":"0"}, "79.6 76.7 46.3 62.0 43.2 61.5"),
    ({"model":"LLaMA 30B","method":"LoRA QKVO16","shots":"0"}, "81.8 80.3 48.2 61.6 42.8 62.9"),
    ({"model":"LLaMA 7B","method":"PEQA","shots":"0","weight_bits":"4","format":"Per-channel without groups"}, "77.9 71.4 42.4 57.2 42.0 58.2"),
    ({"model":"LLaMA 13B","method":"PEQA","shots":"0","weight_bits":"4","format":"Per-channel without groups"}, "78.9 74.0 46.4 62.5 42.8 60.9"),
    ({"model":"LLaMA 30B","method":"PEQA","shots":"0","weight_bits":"4","format":"Per-channel without groups"}, "80.3 78.4 49.8 63.3 42.8 62.9"),
    ({"model":"LLaMA 7B","method":"LLaMA","shots":"5"}, "79.4 75.3 45.6 65.8 44.0 62.0"),
    ({"model":"LLaMA 13B","method":"LLaMA","shots":"5"}, "80.0 78.4 50.4 70.8 47.2 65.4"),
    ({"model":"LLaMA 30B","method":"LLaMA","shots":"5"}, "82.5 82.2 56.2 74.9 47.0 68.6"),
    ({"model":"LLaMA 7B","method":"LoRA QKVO16","shots":"5"}, "79.9 75.2 46.4 66.5 47.2 63.0"),
    ({"model":"LLaMA 13B","method":"LoRA QKVO16","shots":"5"}, "81.1 78.8 53.5 72.4 47.0 66.6"),
    ({"model":"LLaMA 30B","method":"LoRA QKVO16","shots":"5"}, "84.1 83.3 59.5 79.2 50.6 71.4"),
    ({"model":"LLaMA 7B","method":"PEQA","shots":"5","weight_bits":"4","format":"Per-channel without groups"}, "78.9 73.2 45.1 65.4 44.0 61.3"),
    ({"model":"LLaMA 13B","method":"PEQA","shots":"5","weight_bits":"4","format":"Per-channel without groups"}, "80.7 76.0 50.9 71.6 48.0 65.5"),
    ({"model":"LLaMA 30B","method":"PEQA","shots":"5","weight_bits":"4","format":"Per-channel without groups"}, "82.7 80.2 56.8 75.5 47.6 68.6"),
])

table(10, "Table 7", [
    {"benchmark":"MMLU","metric":"Humanities accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"STEM accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Social Sciences accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Other accuracy","unit":"%","direction":"higher"},
    {"benchmark":"MMLU","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"model":"LLaMA 7B","method":"Baseline"}, "32.6 29.6 38.0 37.9 34.4"),
    ({"model":"LLaMA 13B","method":"Baseline"}, "42.8 36.1 53.3 53.2 46.1"),
    ({"model":"LLaMA 30B","method":"Baseline"}, "54.6 46.5 66.1 63.4 57.4"),
    ({"model":"LLaMA 7B","method":"RTN","weight_bits":"4"}, "28.4 25.6 26.9 31.8 28.3"),
    ({"model":"LLaMA 13B","method":"RTN","weight_bits":"4"}, "30.5 27.2 35.5 38.8 32.8"),
    ({"model":"LLaMA 30B","method":"RTN","weight_bits":"4"}, "39.6 34.0 46.1 49.7 42.1"),
    ({"model":"LLaMA 7B","method":"PEQA","weight_bits":"4"}, "35.7 30.9 38.2 40.0 35.8"),
    ({"model":"LLaMA 13B","method":"PEQA","weight_bits":"4"}, "42.8 37.7 53.6 49.0 45.0"),
    ({"model":"LLaMA 30B","method":"PEQA","weight_bits":"4"}, "51.1 44.1 62.4 60.7 54.3"),
    ({"model":"LLaMA2 7B","method":"Baseline"}, "43.3 37.0 51.8 52.4 45.9"),
    ({"model":"LLaMA2 13B","method":"Baseline"}, "54.4 44.2 63.4 60.8 55.7"),
    ({"model":"LLaMA2 70B","method":"Baseline"}, "65.2 57.9 80.3 74.7 69.1"),
    ({"model":"LLaMA2 7B","method":"RTN","weight_bits":"4","group_size":"256"}, "39.5 35.5 49.3 49.9 43.2"),
    ({"model":"LLaMA2 13B","method":"RTN","weight_bits":"4","group_size":"256"}, "50.2 42.6 61.3 59.7 53.2"),
    ({"model":"LLaMA2 70B","method":"RTN","weight_bits":"4","group_size":"256"}, "63.7 55.9 78.4 71.6 67.0"),
    ({"model":"LLaMA2 7B","method":"PEQA","weight_bits":"4"}, "52.0 38.4 54.1 52.0 48.1"),
    ({"model":"LLaMA2 13B","method":"PEQA","weight_bits":"4"}, "60.5 45.0 63.3 57.0 55.3"),
    ({"model":"LLaMA2 70B","method":"PEQA","weight_bits":"4"}, "73.9 55.3 77.8 68.2 67.5"),
],
    shots="5")

coverage("Tables 3, 6 and 7 include language modeling, commonsense tasks and five-shot MMLU. Parenthesized gains, model size and the separate grouping and tuning panels are excluded.")
