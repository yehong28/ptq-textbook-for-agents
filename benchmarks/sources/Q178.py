# Q178  OBCache: Optimal Brain KV Cache Pruning for Efficient Long-Context LLM Inference

table(8, "Table 1", [
    {"benchmark":"RULER-4K"},
    {"benchmark":"RULER-32K"},
], [
    ({"method":"Full KV"}, "95.3 88.6"),
],
    model="LLaMA-3.1-8B",
    metric="Average exact match",
    direction="higher",
    notes="Average over 13 tasks.")

table(8, "Table 1", [
    {"benchmark":"RULER-4K","prompt":"Q-Aware","protocol":"Budget 10%"},
    {"benchmark":"RULER-4K","prompt":"Q-Aware","protocol":"Budget 20%"},
    {"benchmark":"RULER-4K","prompt":"Q-Aware","protocol":"Budget 30%"},
    {"benchmark":"RULER-4K","prompt":"Q-Aware","protocol":"Budget 40%"},
    {"benchmark":"RULER-4K","prompt":"Q-Aware","protocol":"Budget average"},
    {"benchmark":"RULER-4K","prompt":"Q-Agnostic","protocol":"Budget 10%"},
    {"benchmark":"RULER-4K","prompt":"Q-Agnostic","protocol":"Budget 20%"},
    {"benchmark":"RULER-4K","prompt":"Q-Agnostic","protocol":"Budget 30%"},
    {"benchmark":"RULER-4K","prompt":"Q-Agnostic","protocol":"Budget 40%"},
    {"benchmark":"RULER-4K","prompt":"Q-Agnostic","protocol":"Budget average"},
    {"benchmark":"RULER-32K","prompt":"Q-Aware","protocol":"Budget 10%"},
    {"benchmark":"RULER-32K","prompt":"Q-Aware","protocol":"Budget 20%"},
    {"benchmark":"RULER-32K","prompt":"Q-Aware","protocol":"Budget 30%"},
    {"benchmark":"RULER-32K","prompt":"Q-Aware","protocol":"Budget 40%"},
    {"benchmark":"RULER-32K","prompt":"Q-Aware","protocol":"Budget average"},
    {"benchmark":"RULER-32K","prompt":"Q-Agnostic","protocol":"Budget 10%"},
    {"benchmark":"RULER-32K","prompt":"Q-Agnostic","protocol":"Budget 20%"},
    {"benchmark":"RULER-32K","prompt":"Q-Agnostic","protocol":"Budget 30%"},
    {"benchmark":"RULER-32K","prompt":"Q-Agnostic","protocol":"Budget 40%"},
    {"benchmark":"RULER-32K","prompt":"Q-Agnostic","protocol":"Budget average"},
], [
    ({"method":"H2O"}, "33.5 54.2 67.1 75.3 57.5 18.5 27.6 37.0 43.7 31.7 60.0 72.5 78.5 82.5 73.4 21.1 27.5 34.4 42.9 31.5"),
    ({"method":"H2O + OBCACHE-V"}, "37.7 57.1 68.6 76.0 59.9 19.6 28.2 36.5 44.9 32.3 62.7 73.5 80.4 84.3 75.2 20.0 27.7 36.7 46.0 32.6"),
    ({"method":"H2O + OBCACHE-K"}, "47.7 65.9 75.4 81.3 67.6 23.3 34.9 44.7 52.7 38.9 65.1 76.6 82.7 86.5 77.7 24.4 31.3 40.1 48.8 36.2"),
    ({"method":"H2O + OBCACHE-V&K"}, "46.3 67.5 75.6 82.0 67.8 23.3 35.4 46.4 54.7 40.0 66.0 76.8 83.0 86.7 78.1 24.9 31.9 40.6 49.5 36.7"),
    ({"method":"TOVA"}, "61.8 73.6 78.6 84.0 74.5 16.4 32.2 42.1 48.6 34.8 71.6 76.5 79.1 81.9 77.3 21.6 29.5 35.1 42.2 32.1"),
    ({"method":"TOVA + OBCACHE-V"}, "64.9 74.8 80.0 85.4 76.3 18.8 34.6 44.3 50.7 37.1 72.3 76.9 79.9 83.2 78.1 22.3 30.9 36.8 44.0 33.5"),
    ({"method":"TOVA + OBCACHE-K"}, "65.3 75.0 80.2 85.7 76.5 20.3 36.9 46.1 52.5 39.0 73.0 78.0 81.1 83.1 78.8 23.7 30.5 37.5 44.9 34.1"),
    ({"method":"TOVA + OBCACHE-V&K"}, "65.5 75.3 80.1 85.8 76.7 21.5 37.0 46.0 52.3 39.2 72.7 77.9 81.4 83.2 78.8 23.7 30.9 37.8 44.7 34.3"),
    ({"method":"SnapKV"}, "56.4 71.5 78.8 83.0 72.4 19.4 34.2 44.5 53.4 37.9 69.2 78.9 83.2 86.0 79.3 24.5 31.1 39.0 47.9 35.6"),
    ({"method":"SnapKV + OBCACHE-V"}, "55.8 72.2 77.6 82.0 71.9 18.6 32.1 41.7 50.7 35.8 68.5 78.0 83.7 86.6 79.2 24.3 30.3 37.7 46.3 34.7"),
    ({"method":"SnapKV + OBCACHE-K"}, "59.7 74.0 79.2 82.9 73.9 24.1 38.9 48.3 57.0 42.1 69.4 78.8 83.8 86.6 79.7 26.0 32.1 38.8 48.0 36.2"),
    ({"method":"SnapKV + OBCACHE-V&K"}, "59.0 73.6 78.9 82.9 73.6 22.4 38.5 48.8 58.0 41.9 69.7 79.3 83.6 86.5 79.8 26.2 31.9 39.3 48.2 36.4"),
    ({"method":"AdaKV"}, "58.9 75.4 82.4 86.0 75.7 21.5 39.1 50.5 60.7 43.0 72.2 81.9 86.1 87.5 81.9 26.9 38.2 52.6 64.3 45.5"),
    ({"method":"AdaKV + OBCACHE-V"}, "66.2 81.4 86.0 87.6 80.3 23.9 49.0 61.9 70.9 51.4 76.5 85.4 87.7 88.6 84.6 30.3 46.1 60.9 72.4 52.4"),
    ({"method":"AdaKV + OBCACHE-K"}, "69.2 82.6 86.3 88.3 81.6 29.2 52.0 65.5 73.2 55.0 78.1 86.1 88.0 88.5 85.2 31.7 47.5 63.6 74.8 54.4"),
    ({"method":"AdaKV + OBCACHE-V&K"}, "70.1 82.7 86.3 88.4 81.9 30.0 52.2 65.1 73.6 55.2 78.2 86.1 88.1 88.6 85.2 32.6 48.1 64.2 75.4 55.1"),
],
    model="LLaMA-3.1-8B",
    metric="Average exact match",
    direction="higher",
    notes="Average over 13 tasks.")

coverage("Table 1 includes every setting and both full KV references. Figures and appendix scores are excluded.")
