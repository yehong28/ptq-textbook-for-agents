# LowRA: Accurate and Efficient LoRA Fine-Tuning of LLMs under 2 Bits
ppl = dict(metric="perplexity", direction="lower")
table(4, "Table 1", [dict(model=m, weight_bits=b) for m in ["LLaMA-7b", "LLaMA-13b"] for b in ["2", "4"]], [
    (dict(method="PiSSA"), "1919.63 5.53 1825.68 5.05"),
    (dict(method="LoftQ"), "8.63 5.26 7.27 4.79"),
], benchmark="WikiText-2", protocol="Initialization", **ppl)
llama = [dict(model=m, **c) for m in ["LLaMA-2-7B", "LLaMA-2-13B"] for c in [
    dict(benchmark="WikiText-2", **ppl), dict(benchmark="WikiText-2", metric="accuracy", direction="higher"),
    dict(benchmark="Open-Assistant", **ppl)]]
bart = [dict(model="BART-large", benchmark=b, metric=m, direction="higher") for b in ["XSUM", "CNN/DailyMail"] for m in ("ROUGE1", "ROUGE2", "ROUGEL")]
table(8, "Table 2", llama + bart, [
    (dict(method="QLoRA", effective_bits="4.00"), "6.22 0.583 3.52 4.79 0.628 3.25 39.07 16.31 31.09 41.18 18.32 27.58"),
    (dict(method="LoftQ", effective_bits="4.00"), "5.26 0.613 3.48 4.79 0.628 3.23 40.34 17.06 31.92 41.12 18.29 27.54"),
    (dict(method="LowRA", effective_bits="4.00"), "5.25 0.612 3.48 4.79 0.628 3.23 40.27 17.18 32.06 40.95 18.12 27.54"),
    (dict(method="QLoRA", effective_bits="3.00"), "7.13 0.566 4.56 6.06 0.588 3.88 17.60 2.68 13.93 15.34 1.12 10.44"),
    (dict(method="LoftQ", effective_bits="3.00"), "6.87 0.571 4.42 5.91 0.591 3.79 37.23 14.34 29.30 40.47 17.75 26.88"),
    (dict(method="LowRA", effective_bits="3.00"), "5.84 0.593 3.87 5.24 0.611 3.50 38.84 15.68 30.57 40.85 18.12 27.23"),
    (dict(method="QLoRA", effective_bits="2.50"), "8.05 0.546 5.17 6.84 0.568 4.36 15.33 1.97 12.55 13.68 1.04 9.99"),
    (dict(method="LoftQ", effective_bits="2.50"), "7.72 0.552 4.98 6.70 0.572 4.21 34.48 12.26 27.05 39.81 17.19 26.57"),
    (dict(method="LowRA", effective_bits="2.50"), "6.23 0.582 4.11 5.51 0.601 3.64 37.69 14.76 29.53 40.88 18.06 27.01"),
    (dict(method="QLoRA", effective_bits="2.25"), "8.67 0.534 5.59 7.31 0.588 4.64 16.37 2.22 12.84 11.90 1.32 10.25"),
    (dict(method="LoftQ", effective_bits="2.25"), "8.22 0.543 5.24 6.96 0.564 4.46 32.71 10.94 25.37 39.36 16.87 26.29"),
    (dict(method="LowRA", effective_bits="2.25"), "6.40 0.578 4.21 5.66 0.597 3.73 37.29 14.36 29.12 41.01 18.19 27.23"),
    (dict(method="QLoRA", effective_bits="2.00"), "9.17 0.526 6.07 7.64 0.551 5.02 DNC DNC DNC 4.84 0.00 4.36"),
    (dict(method="LoftQ", effective_bits="2.00"), "8.63 0.536 5.68 7.27 0.558 4.75 31.89 10.18 24.59 38.88 16.49 25.85"),
    (dict(method="LowRA", effective_bits="2.00"), "6.60 0.574 4.35 5.79 0.593 3.84 36.75 13.93 28.61 40.15 17.48 26.67"),
    (dict(method="QLoRA", effective_bits="1.90"), "– – – – – – – – – – – –"),
    (dict(method="LoftQ", effective_bits="1.90"), "– – – – – – – – – – – –"),
    (dict(method="LowRA", effective_bits="1.90"), "7.13 0.562 4.94 6.16 0.583 4.22 34.05 11.74 26.49 39.19 16.84 26.35"),
    (dict(method="QLoRA", effective_bits="1.80"), "– – – – – – – – – – – –"),
    (dict(method="LoftQ", effective_bits="1.80"), "– – – – – – – – – – – –"),
    (dict(method="LowRA", effective_bits="1.80"), "7.50 0.553 5.24 6.48 0.575 4.59 33.29 11.19 25.85 39.20 16.69 26.07"),
    (dict(method="QLoRA", effective_bits="1.75"), "– – – – – – – – – – – –"),
    (dict(method="LoftQ", effective_bits="1.75"), "– – – – – – – – – – – –"),
    (dict(method="LowRA", effective_bits="1.75"), "7.76 0.548 5.43 6.65 0.569 4.76 33.09 11.05 25.69 38.54 16.38 25.99"),
], notes="An unsupported precision is marked –. DNC marks failure to converge. LoftQ on BART-large uses the best of two layer orderings.")
table(8, "Table 3", [dict(method=m) for m in ("QLoRA", "LoftQ", "LowRA")], [
    (dict(model="LLaMA 33B", effective_bits="1.25", benchmark="WikiText 2"), "– – 7.46"),
    (dict(model="LLaMA 33B", effective_bits="1.25", benchmark="OpenAssistant"), "– – 5.44"),
    (dict(model="LLaMA 33B", effective_bits="1.15", benchmark="WikiText 2"), "– – 8.00"),
    (dict(model="LLaMA 33B", effective_bits="1.15", benchmark="OpenAssistant"), "– – 5.73"),
    (dict(model="LLaMA 65B", effective_bits="1.15", benchmark="WikiText 2"), "– – 7.49"),
    (dict(model="LLaMA 65B", effective_bits="1.15", benchmark="OpenAssistant"), "– – 4.97"),
], notes="Dashes indicate convergence or memory limitations.", **ppl)
table(9, "Table 4", [dict(metric="loading latency", unit="s", direction="lower")], [
    (dict(method="QLoRA", effective_bits="4"), "220.73"),
    (dict(method="LowRA", effective_bits="4"), "218.17"),
    (dict(method="LowRA", effective_bits="1.5", notes="Reported change –28.6%"), "157.51"),
], benchmark="GPU weight loading", hardware="RTX A4000", model="LLaMA-2-7B", mixed_precision="LoRA tensors in FP32")
table(9, "Table 5", [dict(method="LowRA", effective_bits=b) for b in ("1.5", "2.0", "2.5", "4.0")] + [dict(method="QLoRA", effective_bits="4.0")], [
    (dict(model="LLaMA-2-7B", hardware="RTX 3080"), "32.16 30.33 24.35 9.19 9.40"),
    (dict(model="LLaMA-2-13B", hardware="RTX A4000"), "16.11 14.46 13.64 12.17 11.56"),
], benchmark="Generation", metric="throughput", direction="higher", unit="tokens/s", protocol="Prefill 100, decode 10")
timings = [dict(method="LowRA", effective_bits=b) for b in ("1.5", "2.5", "3", "4")]
timings += [dict(method="QLoRA", effective_bits="4"), dict(method="LowRA vs QLoRA", metric="maximum overhead", unit="%")]
table(9, "Table 6", timings, [
    (dict(model="LLAMA 7B", hardware="RTX A5000", protocol="Sequence length 256, batch 1"), "782.7 789.4 – 782.7 754.3 4.65"),
    (dict(model="LLAMA 7B", hardware="RTX A5000", protocol="Sequence length 512, batch 1"), "1291.8 1295.8 – 1291.8 1268.5 2.15"),
    (dict(model="LLAMA 7B", hardware="RTX A5000", protocol="Sequence length 1024, batch 1"), "2398.1 2399.0 – 2398.1 2383.7 0.64"),
    (dict(model="LLAMA 7B", hardware="RTX A5000", protocol="Sequence length 256, batch 2"), "1268.2 1274.0 – 1268.2 1247.2 2.15"),
    (dict(model="LLAMA 7B", hardware="RTX A5000", protocol="Sequence length 512, batch 2"), "2319.8 2322.0 – 2319.8 2304.8 0.75"),
    (dict(model="LLAMA 13B", hardware="RTX A5000", protocol="Sequence length 256, batch 1"), "1494.7 1494.7 1501.2 1508.0 1444.2 4.42"),
    (dict(model="LLAMA 13B", hardware="RTX A5000", protocol="Sequence length 512, batch 1"), "2486.0 2486.0 OOM OOM OOM –"),
    (dict(model="LLAMA 13B", hardware="RTX A5000", protocol="Sequence length 256, batch 2"), "2457.8 2457.8 OOM OOM OOM –"),
    (dict(model="LLAMA 7B", hardware="A100 80 GB", protocol="Sequence length 256, batch 1"), "632.1 632.4 631.9 639.3 589.1 8.52"),
    (dict(model="LLAMA 7B", hardware="A100 80 GB", protocol="Sequence length 512, batch 1"), "1073.7 1074.6 1072.9 1079.5 1030.8 4.72"),
    (dict(model="LLAMA 7B", hardware="A100 80 GB", protocol="Sequence length 256, batch 2"), "1056.9 1056.2 1055.9 1063.5 1014.9 4.79"),
], benchmark="End-to-end training", metric="runtime per iteration", unit="ms", direction="lower")
coverage("Main-body Tables 1–6. Composite measurements in Table 2 expanded to individual metrics, including one shared DNC marker for all three XSUM metrics. Table 5 uses caption model names. Excludes plots and appendix results.")
