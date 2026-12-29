# Q242  IndexMem: Learned KV-Cache Eviction with Latent Memory for Long-Context LLM Inference

table(6, "Table 1", [
    {"benchmark":"Ruler 4k","protocol":"0%"},
    {"benchmark":"Ruler 4k","protocol":"10%"},
    {"benchmark":"Ruler 4k","protocol":"25%"},
    {"benchmark":"Ruler 4k","protocol":"50%"},
    {"benchmark":"Ruler 4k","protocol":"75%"},
    {"benchmark":"Ruler 4k","protocol":"90%"},
    {"benchmark":"Ruler 16k","protocol":"0%"},
    {"benchmark":"Ruler 16k","protocol":"10%"},
    {"benchmark":"Ruler 16k","protocol":"25%"},
    {"benchmark":"Ruler 16k","protocol":"50%"},
    {"benchmark":"Ruler 16k","protocol":"75%"},
    {"benchmark":"Ruler 16k","protocol":"90%"},
], [
    ({"method":"IndexMem (ours)","model":"Qwen3-8B"}, "95.3 93.8 90.3 78.9 72.9 46.2 92.9 91.6 86.8 80.0 72.2 56.0"),
    ({"method":"KeyDiff","model":"Qwen3-8B"}, "95.3 93.8 89.4 78.6 64.4 37.9 92.9 88.9 82.9 74.5 66.9 53.1"),
    ({"method":"TOVA","model":"Qwen3-8B"}, "95.3 89.0 82.5 77.6 62.4 24.7 92.9 88.3 81.7 76.2 68.7 52.4"),
    ({"method":"SnapKV","model":"Qwen3-8B"}, "95.3 92.6 84.0 55.7 33.1 19.2 92.9 90.1 81.5 62.8 41.7 26.8"),
    ({"method":"PyramidKV","model":"Qwen3-8B"}, "95.3 91.4 75.1 40.8 29.7 19.5 92.9 89.2 76.1 47.8 32.6 22.0"),
    ({"method":"IndexMem (ours)","model":"Mistral-7B"}, "92.1 88.6 85.0 82.8 68.8 41.5 86.1 81.0 75.9 68.5 66.0 52.9"),
    ({"method":"ExpectedAttention","model":"Mistral-7B"}, "92.1 77.1 66.3 44.8 28.1 13.2 86.1 69.5 59.3 41.0 26.2 15.4"),
    ({"method":"TOVA","model":"Mistral-7B"}, "92.1 83.1 78.4 75.5 62.0 29.2 86.1 77.7 73.8 70.1 61.0 47.7"),
    ({"method":"SnapKV","model":"Mistral-7B"}, "92.1 71.5 57.6 41.3 31.9 19.8 86.1 62.3 49.5 36.5 27.1 21.3"),
    ({"method":"PyramidKV","model":"Mistral-7B"}, "92.1 70.8 57.1 38.6 29.6 19.9 86.1 53.4 45.0 33.2 22.9 18.0"),
    ({"method":"IndexMem (ours)","model":"Llama3.1-8B"}, "95.3 95.6 95.6 93.3 78.3 55.2 93.4 93.5 92.9 88.7 74.3 56.0"),
    ({"method":"ExpectedAttention","model":"Llama3.1-8B"}, "95.3 95.7 95.3 92.2 75.9 30.6 93.4 93.4 92.8 86.0 66.4 25.5"),
    ({"method":"TOVA","model":"Llama3.1-8B"}, "95.3 93.2 87.3 76.2 63.3 37.5 93.4 90.9 86.1 77.9 68.4 59.2"),
    ({"method":"SnapKV","model":"Llama3.1-8B"}, "95.3 95.5 88.8 81.8 63.2 43.4 93.4 89.4 82.0 68.0 43.1 25.6"),
    ({"method":"PyramidKV","model":"Llama3.1-8B"}, "95.3 84.5 79.4 65.8 43.6 23.1 93.4 85.2 77.5 62.5 39.6 24.1"),
],
    metric="Score",
    direction="higher",
    notes="Protocol is the stated compression ratio.")

coverage("Table 1 includes every Ruler compression ratio, model and method. Figures and appendices are omitted.")
