# ArborKV: Structure-Aware KV Cache Management for Scaling Tree-based LLM Reasoning
setup = dict(hardware="NVIDIA RTX 4090 24 GB", format="FP16")
llama = "Llama-3.1-8B-Instruct"
qwen = "Qwen2.5-7B-Instruct"
acc = dict(metric="accuracy", unit="%", direction="higher")
peak = dict(metric="peak CUDA memory", unit="GiB", direction="lower")
time = dict(metric="time", unit="s", direction="lower")
table(8, "Table 1", [dict(benchmark=b, **m) for b in ["GSM8K", "MATH500", "Game of 24", "AIME"] for m in [acc, peak]], [
    (dict(method="FullKV", model=llama, protocol="Config-S, ρ=1.00"), "80.1 21.8 79.8 23.5 56.4 22.4 28.3 23.0"),
    (dict(method="H2O", model=llama, protocol="Config-S, ρ=0.50"), "73.9 10.6 72.2 12.4 44.8 11.4 25.6 10.2"),
    (dict(method="StreamingLLM", model=llama, protocol="Config-S, ρ=0.50"), "76.1 11.4 74.2 13.1 45.6 12.1 26.1 13.5"),
    (dict(method="ThinKV", model=llama, protocol="Config-S, ρ=0.50"), "75.3 11.1 73.8 11.5 47.2 11.5 26.5 11.2"),
    (dict(method="ArborKV", model=llama, protocol="Config-S, ρ=0.50"), "77.8 11.0 75.8 12.3 49.1 11.1 27.2 11.5"),
    (dict(method="H2O", model=llama, protocol="Config-S, ρ=0.25"), "65.6 5.1 60.2 6.0 38.6 5.8 20.5 4.9"),
    (dict(method="StreamingLLM", model=llama, protocol="Config-S, ρ=0.25"), "63.1 5.7 62.4 5.8 36.1 5.4 21.6 6.1"),
    (dict(method="ThinKV", model=llama, protocol="Config-S, ρ=0.25"), "67.1 5.3 61.6 5.4 41.5 5.6 23.1 6.2"),
    (dict(method="ArborKV", model=llama, protocol="Config-S, ρ=0.25"), "70.2 5.5 64.8 5.9 44.8 5.8 24.3 6.1"),
    (dict(method="FullKV", model=qwen, protocol="Config-S, ρ=1.00"), "89.6 21.5 81.2 23.1 64.2 20.3 35.6 22.5"),
    (dict(method="H2O", model=qwen, protocol="Config-S, ρ=0.50"), "82.0 12.1 74.8 10.7 52.7 11.2 31.5 10.3"),
    (dict(method="StreamingLLM", model=qwen, protocol="Config-S, ρ=0.50"), "84.6 12.3 76.4 11.6 53.4 11.3 31.9 11.4"),
    (dict(method="ThinKV", model=qwen, protocol="Config-S, ρ=0.50"), "84.0 10.2 76.0 10.6 55.0 10.6 33.2 11.6"),
    (dict(method="ArborKV", model=qwen, protocol="Config-S, ρ=0.50"), "86.2 10.5 77.6 10.9 59.9 10.4 33.8 11.6"),
    (dict(method="H2O", model=qwen, protocol="Config-S, ρ=0.25"), "71.5 5.3 61.6 5.4 42.4 5.3 19.6 5.3"),
    (dict(method="StreamingLLM", model=qwen, protocol="Config-S, ρ=0.25"), "70.1 5.7 62.8 5.9 41.9 4.7 22.4 5.3"),
    (dict(method="ThinKV", model=qwen, protocol="Config-S, ρ=0.25"), "69.1 5.6 65.4 6.0 49.3 5.7 25.0 5.7"),
    (dict(method="ArborKV", model=qwen, protocol="Config-S, ρ=0.25"), "74.9 6.0 67.4 6.1 52.6 4.8 26.1 5.5"),
], **setup)
table(8, "Table 2", [peak, time], [
    (dict(method="FullKV", protocol="Config-L, Nexpand=64"), "5.9 18.5"),
    (dict(method="FullKV", protocol="Config-L, Nexpand=128"), "8.7 32.2"),
    (dict(method="FullKV", protocol="Config-L, Nexpand=256", notes="Table shows dashes. Section 5.3 reports OOM."), "– –"),
    (dict(method="H2O", protocol="Config-L, Nexpand=256"), "5.6 42.5"),
    (dict(method="StreamingLLM", protocol="Config-L, Nexpand=256"), "5.7 41.8"),
    (dict(method="ArborKV", protocol="Config-L, Nexpand=256"), "5.6 38.2"),
], model=llama, benchmark="MATH500", notes="Config-L setting identified by §5.3 and Appendix C.2.", **setup)
table(8, "Table 3", [acc, time, dict(metric="rehydration count")], [
    (dict(method="ArborKV (full)"), "70.2 21.5 2.7"),
    (dict(method="w/o vi (Search Value)"), "68.8 22.1 2.9"),
    (dict(method="w/o ui (Uncertainty)"), "67.5 21.6 2.6"),
    (dict(method="w/o ai (Attention)"), "68.1 22.5 2.5"),
    (dict(method="w/o sibling coord."), "69.1 21.9 2.7"),
    (dict(method="TAE only (no MSVE)"), "65.5 23.4 3.1"),
    (dict(method="MSVE only (no ∆i)"), "59.2 28.5 4.8"),
], model=None, benchmark=None, protocol="Config-S, ρ=0.25", notes="Neither model nor task named in Table 3.", **setup)
table(9, "Table 4", [dict(method=m) for m in ("ThinKV", "ArborKV without rehydration", "ArborKV full")], [
    (dict(benchmark="GSM8K", model=llama), "67.1 68.6 70.2"),
    (dict(benchmark="GSM8K", model=qwen), "69.1 72.1 74.9"),
    (dict(benchmark="MATH500", model=llama), "61.6 63.4 64.8"),
    (dict(benchmark="MATH500", model=qwen), "65.4 66.5 67.4"),
], protocol="Config-S, ρ=0.25", **acc, **setup)
coverage("Main-body Tables 1–4. Uses checkpoints from §5.1 and Config-L identity from Appendix C.2. Table 3 leaves its model and task unspecified. No appendix scores or plots.")
