# LMTC: Quantizing KV Caches for How Attention Reads Them in Omni-Modal LLMs
tasks = [dict(benchmark=x) for x in ["Daily-Omni","WorldSense","OmniVideo","AVUT","VideoMME","OmniBench"]] + [
    dict(benchmark="MMAU-Pro",metric="official aggregate score"), dict(benchmark="Avg",metric="average score")]
def variant(m):
    if m == "BF16":
        return dict(method=m, format="BF16")
    return dict(method=m, effective_bits="3", protocol="Most recent 128 tokens in BF16",
                kv_bits=None if m in ["KVTC","LMTC"] else "2")
table(6, "Table 1", tasks, [
    (variant("BF16"), "59.0 46.0 31.9 62.5 62.7 45.9 47.1 50.7"),
    (variant("KIVI"), "58.7 44.5 31.7 61.2 60.8 44.6 46.3 49.7"),
    (variant("OTT"), "58.4 44.8 31.6 59.9 61.2 44.3 46.0 49.5"),
    (variant("KVTC"), "58.5 44.9 31.5 59.7 61.1 44.1 45.9 49.4"),
    (variant("OScaR"), "56.1 44.4 30.9 61.4 61.3 44.3 46.5 49.3"),
    (variant("LMTC"), "59.2 45.9 32.7 62.0 61.9 45.4 47.0 50.6"),
], model="Qwen2.5-Omni-3B", metric="question accuracy", direction="higher")
table(6, "Table 1", tasks, [
    (variant("BF16"), "61.5 46.6 34.0 65.1 64.8 49.1 50.0 53.0"),
    (variant("KIVI"), "58.2 45.8 33.5 62.8 63.2 48.3 47.8 51.4"),
    (variant("OTT"), "59.6 45.5 33.2 64.0 63.5 47.8 48.0 51.7"),
    (variant("KVTC"), "59.4 45.7 33.5 64.1 63.8 47.6 47.9 51.7"),
    (variant("OScaR"), "61.0 46.4 32.9 64.0 64.0 47.6 49.2 52.2"),
    (variant("LMTC"), "60.8 46.7 34.4 64.8 64.8 49.0 50.0 52.9"),
], model="Qwen2.5-Omni-7B", metric="question accuracy", direction="higher")
table(6, "Table 1", tasks, [
    (variant("BF16"), "61.1 50.0 35.4 65.5 66.7 45.7 54.8 54.2"),
    (variant("KIVI"), "60.9 48.8 34.5 64.8 65.1 45.1 53.3 53.2"),
    (variant("OTT"), "60.4 48.1 33.9 64.3 65.0 44.8 52.6 52.7"),
    (variant("KVTC"), "60.3 48.5 34.3 64.6 65.2 45.0 52.8 53.0"),
    (variant("OScaR"), "59.7 48.1 33.7 64.4 65.1 44.3 54.2 52.8"),
    (variant("LMTC"), "61.1 49.0 34.6 65.3 66.4 45.4 54.8 53.8"),
], model="OmniVinci-9B", metric="question accuracy", direction="higher")
table(6, "Table 2", [dict(split=x) for x in ["ER","SCU","SD","MA","Avg"]], [
    (variant("BF16"), "48.0 22.4 50.0 70.0 47.6"),
    (variant("KIVI"), "45.4 20.8 47.6 68.3 45.5"),
    (variant("OScaR"), "46.3 21.2 48.2 68.7 46.1"),
    (variant("LMTC"), "47.6 22.1 49.6 69.7 47.3"),
], benchmark="StreamingBench Omni-Source", model="Qwen2.5-Omni-7B", metric="accuracy", direction="higher")
table(7, "Table 3", [tasks[i] for i in (0,3,4)], [
    (dict(method="BF16"), "61.5 65.1 64.8"),
    (dict(method="KIVI", effective_bits="3"), "58.2 62.8 63.2"),
    (dict(method="+ Logit-metric transform", effective_bits="3"), "59.3 63.5 63.8"),
    (dict(method="+ Per-modality mean, basis", effective_bits="3"), "59.9 64.1 64.1"),
    (dict(method="+ Water-filling, zero bits", effective_bits="3"), "60.2 64.3 64.5"),
    (dict(method="+ Phase-offset Values", effective_bits="3"), "60.8 64.8 64.8"),
    (dict(method="Random dither for Values", effective_bits="3"), "60.1 64.0 64.4"),
], model="Qwen2.5-Omni-7B", metric="question accuracy", direction="higher", protocol="Cumulative ablation, last row replaces phase-offset rounding")
coverage("Main quality and streaming results and cumulative ablation, Tables 1–3. Other diagnostics, cost and plots excluded.")
