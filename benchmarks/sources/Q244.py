# Q244  Proteus: Lookup-Free Trellis-Coded Quantization by Lattice-Breaking Compute Codes for 2-Bit LLMs

table(8, "Table 2", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower","model":"Llama 2 7B"},
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower","model":"Llama 2 13B"},
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower","model":"Llama 2 70B"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","model":"Llama 2 7B"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","model":"Llama 2 13B"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower","model":"Llama 2 70B"},
], [
    ({"method":"FP16","weight_bits":"16"}, "5.12 4.57 3.12 6.63 6.05 4.97"),
    ({"method":"QuIP#","weight_bits":"2"}, "6.19 5.35 3.91 8.16 7.20 5.71"),
    ({"method":"QTIP","weight_bits":"2"}, "5.91 5.26 3.78 7.76 6.99 5.56"),
    ({"method":"Proteus","weight_bits":"2"}, "5.85 5.10 3.69 7.68 6.82 5.46"),
])

table(9, "Table 3", [
    {"model":"Llama 2 70B","benchmark":"ArcC","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama 2 70B","benchmark":"ArcE","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama 2 70B","benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama 2 70B","benchmark":"WINO","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama 2 13B","benchmark":"ArcC","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama 2 13B","benchmark":"ArcE","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama 2 13B","benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama 2 13B","benchmark":"WINO","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama 2 7B","benchmark":"ArcC","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama 2 7B","benchmark":"ArcE","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama 2 7B","benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"model":"Llama 2 7B","benchmark":"WINO","metric":"Accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FP16","weight_bits":"16"}, "51.1 77.7 81.1 77.0 45.6 73.3 73.5 69.6 40.0 69.3 78.5 67.3"),
    ({"method":"OmniQ","weight_bits":"2"}, "28.7 55.4 68.8 53.2 23.0 44.4 62.6 52.6 21.6 35.2 57.5 51.5"),
    ({"method":"QuIP","weight_bits":"2"}, "34.0 62.2 74.8 67.5 23.5 45.2 62.0 52.8 19.4 26.0 54.6 51.8"),
    ({"method":"AQLM","weight_bits":"2"}, "47.9 77.7 80.4 75.9 38.5 67.0 75.1 69.5 33.6 62.8 73.5 64.6"),
    ({"method":"QuIP#","weight_bits":"2"}, "48.7 77.3 80.3 75.9 39.5 69.3 77.3 67.7 34.6 64.6 75.1 64.9"),
    ({"method":"QTIP","weight_bits":"2"}, "48.1 76.9 80.1 76.5 39.2 70.6 77.8 71.0 35.3 63.9 75.3 66.7"),
    ({"method":"Proteus","weight_bits":"2"}, "49.0 77.0 81.2 76.8 40.0 71.7 77.8 71.0 36.1 64.6 75.9 67.2"),
],
    shots="0",
    evaluator="LM Evaluation Harness",
    prompt="Default templates")

table(9, "Table 4", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"QTIP-HYB (lookup / micro-LUT)"}, "5.9100"),
    ({"method":"MUL-BAL (ours, compute-only)"}, "5.8792"),
    ({"method":"MUL-BAL + Stage I + Stage II"}, "5.8594"),
    ({"method":"MUL-BAL + Stage I + Stage II + Stage III"}, "5.8521"),
    ({"method":"QTIP-1MAD + Stage I + Stage II + Stage III"}, "5.8794"),
],
    model="Llama 2 7B",
    weight_bits="2")

coverage("Tables 2–4 include all perplexities, accuracy comparisons and stage ablations. Code diagnostics, decoding measurements and appendix tables are excluded.")
