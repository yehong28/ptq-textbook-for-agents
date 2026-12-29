# Q226  Rethinking 1-bit Optimization Leveraging Pre-trained Large Language Models

table(7, "Table 2", [
    {"benchmark":"Wiki2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"PTB","metric":"Perplexity","direction":"lower"},
    {"benchmark":"Wiki2, C4 and PTB","metric":"Average perplexity","direction":"lower"},
    {"benchmark":"BoolQ","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"HS","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"WG","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-e","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"ARC-c","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"OBQA","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"Seven tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"model":"OPT 125M","method":"OPT","effective_bits":"16.0"}, "27.7 26.6 39.0 31.1 55.4 62.0 31.3 50.3 40.0 22.8 28.0 41.4"),
    ({"model":"SmolLM 135M","method":"SmolLM","effective_bits":"16.0"}, "17.6 22.1 36.3 25.3 60.2 68.2 42.6 53.0 56.3 28.8 34.4 49.1"),
    ({"model":"Pythia 160M","method":"Pythia","effective_bits":"16.0"}, "26.6 28.9 45.5 33.6 51.3 62.1 31.3 49.6 39.1 24.0 26.8 40.6"),
    ({"model":"FBI-LLM 130M","method":"FBI-LLM","effective_bits":"1.01"}, "28.2 26.9 136.6 63.9 62.1 59.3 28.7 51.0 34.9 20.5 26.4 40.4"),
    ({"model":"BinaryLLM 135M","method":"BinaryLLM","effective_bits":"1.01"}, "26.8 28.1 51.1 35.3 60.4 62.0 31.2 51.8 41.5 24.2 28.6 42.8"),
    ({"model":"OPT 1.3B","method":"OPT","effective_bits":"16.0"}, "14.6 16.1 20.3 17.0 57.8 72.5 53.7 59.5 51.0 29.5 33.4 51.1"),
    ({"model":"LLaMA3 1.3B","method":"LLaMA3","effective_bits":"16.0"}, "9.8 14.0 17.6 13.8 64.0 74.5 63.7 60.5 60.4 36.4 26.6 55.2"),
    ({"model":"BitNet 1.3B","method":"BitNet","effective_bits":"1.59"}, "24.1 21.8 145.1 63.7 56.7 68.8 37.7 55.8 54.9 24.2 19.6 45.4"),
    ({"model":"OneBit-OPT 1.3B","method":"OneBit-OPT","effective_bits":"1.02"}, "25.4 23.0 - - 59.5 62.6 34.3 51.1 41.3 24.1 - -"),
    ({"model":"FBI-LLM 1.3B","method":"FBI-LLM","effective_bits":"1.01"}, "12.6 13.8 39.3 21.9 60.3 69.0 42.3 54.0 43.6 25.3 29.6 46.3"),
    ({"model":"BinaryLLM 1.3B","method":"BinaryLLM","effective_bits":"1.01"}, "14.7 18.4 27.0 20.0 60.4 70.0 49.6 56.4 47.4 26.0 30.8 48.7"),
    ({"model":"OPT 2.7B","method":"OPT","effective_bits":"16.0"}, "12.5 14.3 18.0 14.9 60.4 74.8 60.6 61.0 54.4 31.3 35.2 54.0"),
    ({"model":"Pythia 2.8B","method":"Pythia","effective_bits":"16.0"}, "10.2 14.6 18.3 14.4 64.7 73.7 59.3 60.1 58.8 33.0 35.6 55.0"),
    ({"model":"LLaMA3 3.0B","method":"LLaMA3","effective_bits":"16.0"}, "7.8 13.5 11.3 10.9 73.4 77.5 73.6 69.9 71.6 46.0 43.0 65.0"),
    ({"model":"OneBit-OPT 2.7B","method":"OneBit-OPT","effective_bits":"1.02"}, "21.9 20.8 - - 54.3 63.9 38.2 51.7 43.4 24.4 - -"),
    ({"model":"BitNet 3.0B","method":"BitNet","effective_bits":"1.59"}, "10.0 9.8 85.0 34.9 61.5 71.5 42.9 59.3 61.4 28.3 61.5 50.2"),
    ({"model":"BinaryLLM 3.0B","method":"BinaryLLM","effective_bits":"1.01"}, "12.4 17.1 20.4 16.6 62.2 72.7 58.3 66.4 63.1 34.4 42.0 57.0"),
])

coverage("Table 2 includes all architectures and sizes, three corpora and seven downstream tasks. Training settings, ablations and appendix panels are omitted.")
