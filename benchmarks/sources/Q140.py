# QuantSpec: Self-Speculative Decoding with Hierarchical Quantized KV Cache
table(5, "Table 2", [dict(benchmark=b) for b in ("WikiText2", "C4")], [
    (dict(method="FP16 (Baseline)", kv_bits="16"), "6.4595 7.2617"),
    (dict(method="INT8 (QuantSpec target)", kv_bits="8", group_size="128", protocol="Residual length 256"), "6.4696 7.2620"),
], model="Llama-2-7B", metric="perplexity", direction="lower")
table(6, "Table 3", [dict(protocol="Key cache " + p) for p in ["token-wise", "channel-wise"]], [
    (dict(method="Value cache token-wise"), "6.587 6.507"),
    (dict(method="Value cache channel-wise"), "7.041 6.911"),
], model="Llama-2-7B", benchmark="WikiText-2", metric="perplexity", direction="lower", group_size="128")
table(8, "Table 4", [
    dict(metric="acceptance rate", direction="higher", unit="%"),
    dict(metric="peak GPU memory", direction="lower", unit="GB"),
    dict(metric="speedup over AR", direction="higher", unit="×"),
], [
    (dict(method="StreamingLLM", model="Llama-2-7B-32K-Instruct", benchmark="PG19", protocol="Context 4k, batch size 1", hardware="1 NVIDIA RTX A6000"), "88.87 15.20 1.13"),
    (dict(method="SnapKV", model="Llama-2-7B-32K-Instruct", benchmark="PG19", protocol="Context 4k, batch size 1", hardware="1 NVIDIA RTX A6000"), "93.59 15.39 1.17"),
    (dict(method="QuantSpec", model="Llama-2-7B-32K-Instruct", benchmark="PG19", protocol="Context 4k, batch size 1", hardware="1 NVIDIA RTX A6000"), "92.46 16.26 1.35"),
    (dict(method="StreamingLLM", model="Llama-2-7B-32K-Instruct", benchmark="PG19", protocol="Context 8k, batch size 1", hardware="1 NVIDIA RTX A6000"), "90.31 17.75 1.27"),
    (dict(method="SnapKV", model="Llama-2-7B-32K-Instruct", benchmark="PG19", protocol="Context 8k, batch size 1", hardware="1 NVIDIA RTX A6000"), "94.39 18.10 1.31"),
    (dict(method="QuantSpec", model="Llama-2-7B-32K-Instruct", benchmark="PG19", protocol="Context 8k, batch size 1", hardware="1 NVIDIA RTX A6000"), "89.88 17.66 1.44"),
    (dict(method="StreamingLLM", model="Llama-2-7B-32K-Instruct", benchmark="Multi-LexSum", protocol="Context 8k, batch size 1", hardware="1 NVIDIA RTX A6000"), "90.78 17.75 1.27"),
    (dict(method="SnapKV", model="Llama-2-7B-32K-Instruct", benchmark="Multi-LexSum", protocol="Context 8k, batch size 1", hardware="1 NVIDIA RTX A6000"), "55.55 18.10 1.01"),
    (dict(method="QuantSpec", model="Llama-2-7B-32K-Instruct", benchmark="Multi-LexSum", protocol="Context 8k, batch size 1", hardware="1 NVIDIA RTX A6000"), "91.23 17.66 1.61"),
    (dict(method="StreamingLLM", model="Llama-2-7B-32K-Instruct", benchmark="Multi-LexSum", protocol="Context 32k, batch size 1", hardware="1 NVIDIA RTX A6000"), "91.19 32.61 1.84"),
    (dict(method="SnapKV", model="Llama-2-7B-32K-Instruct", benchmark="Multi-LexSum", protocol="Context 32k, batch size 1", hardware="1 NVIDIA RTX A6000"), "72.54 33.96 1.63"),
    (dict(method="QuantSpec", model="Llama-2-7B-32K-Instruct", benchmark="Multi-LexSum", protocol="Context 32k, batch size 1", hardware="1 NVIDIA RTX A6000"), "91.16 25.84 2.08"),
    (dict(method="StreamingLLM", model="LWM-Text-Chat-128k", benchmark="∞BENCH Sum", protocol="Context 16k, batch size 1", hardware="1 NVIDIA RTX A6000"), "87.41 22.63 1.49"),
    (dict(method="SnapKV", model="LWM-Text-Chat-128k", benchmark="∞BENCH Sum", protocol="Context 16k, batch size 1", hardware="1 NVIDIA RTX A6000"), "88.61 23.33 1.50"),
    (dict(method="QuantSpec", model="LWM-Text-Chat-128k", benchmark="∞BENCH Sum", protocol="Context 16k, batch size 1", hardware="1 NVIDIA RTX A6000"), "91.64 20.36 1.78"),
    (dict(method="StreamingLLM", model="LWM-Text-Chat-128k", benchmark="∞BENCH Sum", protocol="Context 32k, batch size 1", hardware="1 NVIDIA RTX A6000"), "85.38 32.63 1.15"),
    (dict(method="SnapKV", model="LWM-Text-Chat-128k", benchmark="∞BENCH Sum", protocol="Context 32k, batch size 1", hardware="1 NVIDIA RTX A6000"), "84.55 33.98 1.78"),
    (dict(method="QuantSpec", model="LWM-Text-Chat-128k", benchmark="∞BENCH Sum", protocol="Context 32k, batch size 1", hardware="1 NVIDIA RTX A6000"), "90.99 25.86 1.99"),
    (dict(method="StreamingLLM", model="LWM-Text-Chat-128k", benchmark="Multi-LexSum", protocol="Context 64k, batch size 1", hardware="2 NVIDIA RTX A6000"), "78.95 52.96 2.16"),
    (dict(method="SnapKV", model="LWM-Text-Chat-128k", benchmark="Multi-LexSum", protocol="Context 64k, batch size 1", hardware="2 NVIDIA RTX A6000"), "82.79 55.66 2.11"),
    (dict(method="QuantSpec", model="LWM-Text-Chat-128k", benchmark="Multi-LexSum", protocol="Context 64k, batch size 1", hardware="2 NVIDIA RTX A6000"), "92.18 38.18 2.23"),
    (dict(method="StreamingLLM", model="LWM-Text-Chat-128k", benchmark="Multi-LexSum", protocol="Context 128k, batch size 1", hardware="2 NVIDIA RTX A6000"), "- OOM -"),
    (dict(method="SnapKV", model="LWM-Text-Chat-128k", benchmark="Multi-LexSum", protocol="Context 128k, batch size 1", hardware="2 NVIDIA RTX A6000"), "- OOM -"),
    (dict(method="QuantSpec", model="LWM-Text-Chat-128k", benchmark="Multi-LexSum", protocol="Context 128k, batch size 1", hardware="2 NVIDIA RTX A6000"), "94.31 61.22 2.49"),
], notes="Mean over 10 examples. Acceptance at optimal speculation length.")
kernel = [dict(protocol="Context " + c) for c in ("64k", "256k")]
table(8, "Table 5", kernel, [
    (dict(method="FlashAttention (FP16)", format="FP16"), "3.07 6.16"),
    (dict(method="QuantSpec INT 8", kv_bits="8"), "1.08 4.06"),
    (dict(method="QuantSpec INT 4", kv_bits="4"), "0.54 2.15"),
    (dict(method="QuantSpec INT 8", kv_bits="8", metric="speedup", direction="higher", unit="×"), "1.44 1.51"),
    (dict(method="QuantSpec INT 4", kv_bits="4", metric="speedup", direction="higher", unit="×"), "2.88 2.86"),
], benchmark="Attention kernel", model=None, metric="latency", unit="ms", direction="lower", hardware="NVIDIA RTX A6000",
   notes="Table 5 does not specify a model. First column says 64k while §5.2.1 discusses 128k. Ratios as printed.")
coverage("Tables 2–5. Table 1 is asymptotic. Table 3 has keys in columns and values in rows, verified in the PDF. Table 5 preserves reported speedups even where inconsistent with the latency ratio. Excludes figures and appendices.")
