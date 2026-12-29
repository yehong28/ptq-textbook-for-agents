# Q267  HitNet: Hybrid Ternary Recurrent Neural Network

table(8, "Table 2", [
    {"protocol":"λ = 0.1"},
    {"protocol":"λ = 0.2"},
    {"protocol":"λ = 0.3"},
    {"protocol":"λ = 0.4"},
    {"protocol":"λ = 0.5"},
    {"protocol":"λ = 0.6"},
    {"protocol":"λ = 0.7"},
    {"protocol":"λ = 0.8"},
    {"protocol":"λ = 0.9"},
    {"protocol":"λ = 1"},
], [
    ({"method":"Full precision"}, "123.5 100.1 96.4 96.3 95.8 96.7 97.1 97.1 97.1 97.2"),
    ({"method":"HitNet"}, "136.4 115.7 110.6 110.3 112.8 114.6 115.6 116.3 119.9 120.1"),
],
    metric="Perplexity per word",
    split="test",
    direction="lower",
    model="LSTM",
    benchmark="PTB")

table(8, "Table 3", [
    {"method":"Kapur et al.[28]"},
    {"method":"He et al.[24]"},
    {"method":"Zhou et al.[26]"},
    {"method":"HitNet(ours)"},
    {"method":"FP(baseline)"},
], [
    ({"model":"LSTM"}, "152.2 152 126 110.3 97.2"),
    ({"model":"GRU"}, "N/A 150 142 113.5 102.7"),
],
    metric="Perplexity per word",
    split="test",
    direction="lower",
    benchmark="PTB")

table(9, "Table 4", [
    {"model":"LSTM","method":"HitNet"},
    {"model":"LSTM","method":"Full Precision"},
    {"model":"GRU","method":"HitNet"},
    {"model":"GRU","method":"Full Precision"},
], [
    ({"benchmark":"Wikidata-2"}, "126.72 114.37 132.49 124.5"),
    ({"benchmark":"Text8"}, "169.1 151.4 172.6 158.2"),
],
    metric="Perplexity per word",
    split="test",
    direction="lower",
    notes="Table body says Wikidata-2, caption says Wiki-2.")

coverage("Tables 2–4 include test PPW for both architectures and all slope settings. Table 1 and plotted curves are excluded.")
