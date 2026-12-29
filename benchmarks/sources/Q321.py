# Q321 | ZeroQuant: Efficient and Affordable Post-Training Quantization for Large-Scale Transformers

table(
    4, "Table 1",
    [
        {"benchmark": "Lambada","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "OpenBookQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ReCoRd","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Ave. 19 Tasks","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Wikitext-2","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "W16A16","weight_bits": "16","activation_bits": "16","format": "W16A16"}, "49.3 66.3 29.4 53.8 75.1 38.9 21.5"),
        ({"method": "PTQ","weight_bits": "8","activation_bits": "16","format": "W8A16"}, "49.3 66.1 29.6 54.2 74.8 38.5 22.1"),
        ({"method": "PTQ","weight_bits": "16","activation_bits": "8","format": "W16A8"}, "44.7 64.8 28.2 52.7 69.2 37.8 24.6"),
        ({"method": "PTQ","weight_bits": "8","activation_bits": "8","format": "W8A8"}, "42.6 64.1 28.0 53.1 67.5 37.8 26.2"),
        ({"method": "PTQ","weight_bits": "4/8","activation_bits": "16","format": "W4/8A16"}, "0.00 51.4 30.2 52.7 16.1 28.9 1.76e5"),
    ],
    model="GPT-3 350M",
    shots="0",
)

table(
    8, "Table 4",
    [
        {"benchmark": "Lambada","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "OpenBookQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ReCoRd","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Ave. 19 Tasks","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Wikitext-2","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "W16A16","weight_bits": "16","activation_bits": "16","format": "W16A16"}, "49.3 66.3 29.4 53.8 75.1 38.9 21.5"),
        ({"method": "PTQ","weight_bits": "8","activation_bits": "8","format": "W8A8"}, "42.6 64.1 28.0 53.1 67.5 37.8 26.2"),
        ({"method": "ZeroQuant","weight_bits": "8","activation_bits": "8","format": "W8A8"}, "51.0 66.5 29.2 53.4 74.9 38.7 21.7"),
        ({"method": "PTQ","weight_bits": "4/8","activation_bits": "16","format": "W4/8A16"}, "0.00 51.4 30.2 52.7 16.1 28.9 1.76e5"),
        ({"method": "ZeroQuant","weight_bits": "4/8","activation_bits": "16","format": "W4/8A16"}, "10.1 58.5 27.2 52.0 56.5 33.5 88.6"),
        ({"method": "ZeroQuant-LKD","weight_bits": "4/8","activation_bits": "16","format": "W4/8A16"}, "39.8 63.8 29.4 53.1 70.1 37.0 30.6"),
        ({"method": "ZeroQuant","weight_bits": "4/8","activation_bits": "8","format": "W4/8A8"}, "10.5 57.7 28.0 52.7 55.3 33.4 92.1"),
        ({"method": "ZeroQuant-LKD","weight_bits": "4/8","activation_bits": "8","format": "W4/8A8"}, "37.4 61.8 28.2 53.1 68.5 36.6 31.1"),
    ],
    model="GPT-3 350M",
    shots="0",
)

table(
    9, "Table 5",
    [
        {"benchmark": "Lambada","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "OpenBookQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ReCoRd","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Ave. 19 Tasks","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Wikitext-2","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "W16A16","weight_bits": "16","activation_bits": "16","format": "W16A16"}, "61.3 71.4 33.6 53.1 82.6 42.4 15.3"),
        ({"method": "PTQ","weight_bits": "8","activation_bits": "8","format": "W8A8"}, "54.8 67.7 16.6 54.5 75.7 40.5 18.9"),
        ({"method": "ZeroQuant","weight_bits": "8","activation_bits": "8","format": "W8A8"}, "62.6 70.7 33.4 52.7 80.9 42.3 15.7"),
        ({"method": "PTQ","weight_bits": "4/8","activation_bits": "16","format": "W4/8A16"}, "0.00 50.4 27.0 50.9 15.8 29.0 1.35e5"),
        ({"method": "ZeroQuant","weight_bits": "4/8","activation_bits": "16","format": "W4/8A16"}, "43.9 66.5 30.0 52.7 77.3 39.38 21.9"),
        ({"method": "ZeroQuant-LKD","weight_bits": "4/8","activation_bits": "16","format": "W4/8A16"}, "59.4 69.5 31.6 52.7 79.7 41.5 17.6"),
        ({"method": "ZeroQuant","weight_bits": "4/8","activation_bits": "8","format": "W4/8A8"}, "46.8 66.4 28.8 52.7 76.2 39.24 24.1"),
        ({"method": "ZeroQuant-LKD","weight_bits": "4/8","activation_bits": "8","format": "W4/8A8"}, "48.7 68.1 29.0 52.0 77.4 39.90 18.2"),
    ],
    model="GPT-3 1.3B",
    shots="0",
)

table(
    10, "Table 7",
    [
        {"benchmark": "PTB","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Wikitext-2","metric": "Perplexity","direction": "lower"},
        {"benchmark": "Wikitext-103","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "W16A16","weight_bits": "16","activation_bits": "16"}, "20.47 10.35 10.35"),
        ({"method": "W8A8","weight_bits": "8","activation_bits": "8"}, "20.97 10.51 10.52"),
    ],
    model="GPT-J 6B",
    shots="0",
)

table(
    10, "Table 8",
    [
        {"benchmark": "Lambada","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Ave. 19 Tasks","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "W16A16","weight_bits": "16","activation_bits": "16"}, "71.7 77.7 50.5"),
        ({"method": "W8A8/16","weight_bits": "8","activation_bits": "8/16"}, "71.9 78.3 50.4"),
    ],
    model="GPT-NeoX 20B",
    shots="0",
)

table(
    10, "Table 10",
    [
        {"benchmark": "Lambada","metric": "Accuracy","direction": "higher"},
        {"benchmark": "PIQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "OpenBookQA","metric": "Accuracy","direction": "higher"},
        {"benchmark": "RTE","metric": "Accuracy","direction": "higher"},
        {"benchmark": "ReCoRd","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Ave. 19 Tasks","metric": "Accuracy","direction": "higher"},
        {"benchmark": "Wikitext-2","metric": "Perplexity","direction": "lower"},
    ],
    [
        ({"method": "ZeroQuant","training": "—"}, "10.5 57.7 28.0 52.7 55.3 33.4 92.1"),
        ({"method": "ZeroQuant-LKD","training": "Random data"}, "26.1 59.3 29.2 50.5 64.9 34.5 40.6"),
        ({"method": "ZeroQuant-LKD","training": "Wikipedia"}, "33.9 62.4 28.0 52.7 69.5 36.2 30.4"),
        ({"method": "ZeroQuant-LKD","training": "Original data"}, "37.4 61.8 28.2 53.1 68.5 36.6 31.1"),
    ],
    model="GPT-3 350M",
    shots="0",
    weight_bits="4/8",
    activation_bits="8",
)

coverage("Extracted Table 1 (p. 4), Table 4 (p. 8), Table 5 (p. 9), Table 7 (p. 10), Table 8 (p. 10), Table 10 (p. 10). GPT-family quality columns only. Time costs, BERT results and latency panels remain untranscribed. Other tables, figures and appendix results remain outside this extraction.")
