# Q185  EpiCache: Episodic KV Cache Management for Long-Term Conversation on Resource-Constrained Environments

table(7, "Table 1", [
    {"benchmark":"RealTalk","split":"Single"},
    {"benchmark":"RealTalk","split":"Cross"},
    {"benchmark":"RealTalk","split":"Temp."},
    {"benchmark":"LoCoMo","split":"Single"},
    {"benchmark":"LoCoMo","split":"Cross"},
    {"benchmark":"LoCoMo","split":"Temp."},
], [
    ({"method":"Full KV","protocol":"M = -"}, "60.3 55.4 61.7 34.1 32.8 32.6"),
    ({"method":"RAG-2K","protocol":"M = 4K"}, "31.8 27.9 17.6 24.2 20.0 5.5"),
    ({"method":"RAG-2K","protocol":"M = 8K"}, "38.4 31.9 22.4 31.6 27.8 7.3"),
    ({"method":"KVzip","protocol":"M = 4K"}, "26.7 21.8 22.8 13.7 15.7 13.7"),
    ({"method":"KVzip","protocol":"M = 8K"}, "37.5 35.9 35.0 24.5 24.3 23.0"),
    ({"method":"EPICACHE","protocol":"M = 4K"}, "45.3 40.3 41.5 29.8 25.8 22.3"),
    ({"method":"EPICACHE","protocol":"M = 8K"}, "54.6 50.8 55.7 33.3 32.7 29.2"),
],
    metric="Score",
    direction="higher",
    model="Qwen3-4B")

coverage("Table 1 includes both conversation datasets at every budget. Ablation, efficiency and figure values are excluded.")
