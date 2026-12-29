# RateQuant: Attention-Aware Rate–Distortion Allocation for KV Cache Quantization
models = ["Qwen3-4B", "Qwen3-8B", "Llama-3.1-8B-Instruct"]
setup = dict(weight_bits="16", calibration="WikiText-2 training windows, length 2048")
table(6, "Table 1", [dict(model=m, kv_bits=b) for m in models for b in ["2", "2.5", "3"]], [
    (dict(method="Uniform", format="TQ"), "323.66 25.49 23.58 61.34 11.81 10.96 12.18 8.46 7.83"),
    (dict(method="KV-sep", format="TQ"), "85.28 29.30 15.54 20.54 11.19 10.23 12.18 8.27 7.81"),
    (dict(method="KVTuner", format="TQ"), "19.97 14.69 13.34 13.62 10.55 9.72 16.98 8.76 7.80"),
    (dict(method="RateQuant", format="TQ"), "17.10 13.84 12.97 11.90 10.04 9.70 9.50 7.99 7.63"),
    (dict(method="Uniform", format="QuaRot"), "3111.04 21.96 15.31 383.61 13.42 10.16 31.86 9.24 7.88"),
    (dict(method="KV-sep", format="QuaRot"), "3111.04 17.48 14.46 383.61 10.76 9.80 31.86 8.52 7.88"),
    (dict(method="KVTuner", format="QuaRot"), "585.05 17.23 14.47 530.10 10.73 10.11 280.78 8.53 8.09"),
    (dict(method="RateQuant", format="QuaRot"), "32.39 15.45 14.12 21.18 10.34 9.63 14.11 8.25 7.64"),
], benchmark="WikiText-2", metric="perplexity", direction="lower", split="test", **setup)
long = ["MultiFieldQA-en", "2WikiMQA", "SAMSum", "PassageRetrieval-en", "LCC"]
table(7, "Table 2", [dict(format=f, benchmark="LongBench / " + t) for f in ["TQ", "QuaRot"] for t in long], [
    (dict(method="Uniform", kv_bits="2"), "17.55 8.35 17.18 7.21 33.56 4.49 1.52 4.36 1.45 22.10"),
    (dict(method="KV-sep", kv_bits="2"), "26.25 13.23 26.30 11.59 37.73 4.49 1.52 4.36 1.45 22.10"),
    (dict(method="KVTuner", kv_bits="2"), "21.53 10.49 27.42 10.27 42.65 2.11 0.33 2.59 0.82 22.53"),
    (dict(method="RateQuant", kv_bits="2"), "36.97 21.06 37.33 49.51 46.92 15.52 6.36 17.46 8.46 28.98"),
    (dict(method="Uniform", kv_bits="2.5"), "36.22 24.47 34.46 35.81 50.40 32.88 20.34 32.20 34.54 45.99"),
    (dict(method="KV-sep", kv_bits="2.5"), "40.21 27.39 38.10 59.27 55.06 43.68 28.29 40.48 73.04 57.80"),
    (dict(method="KVTuner", kv_bits="2.5"), "42.11 29.77 39.65 76.56 52.19 44.16 28.50 40.65 73.97 57.81"),
    (dict(method="RateQuant", kv_bits="2.5"), "49.04 36.28 41.81 92.95 58.97 48.11 32.45 42.21 88.42 58.52"),
    (dict(method="Uniform", kv_bits="3"), "38.91 28.90 39.54 47.96 57.56 45.07 32.24 42.38 90.98 61.13"),
    (dict(method="KV-sep", kv_bits="3"), "46.64 33.38 41.91 95.08 62.18 50.21 35.65 42.95 95.00 61.81"),
    (dict(method="KVTuner", kv_bits="3"), "47.73 36.06 42.21 90.89 58.98 48.23 34.81 41.90 92.22 58.33"),
    (dict(method="RateQuant", kv_bits="3"), "50.58 39.49 43.65 98.31 64.18 52.56 39.07 43.49 95.60 62.53"),
], model="Mean of " + ", ".join(models), metric="score", direction="higher", protocol="Frozen allocation", **setup)
changes = [dict(metric="distortion reduction from anchor", direction="higher"), dict(metric="gap to best of 16", direction="lower")]
table(8, "Table 3", [dict(model=m, **col) for m in models for col in changes], [
    (dict(protocol="Round 1", format="TQ"), "57.55 0.029 53.35 0.003 19.85 0.109"),
    (dict(protocol="Round 2", format="TQ"), "65.61 0.102 51.79 0.000 9.70 0.032"),
    (dict(protocol="Round 1", format="QuaRot"), "67.53 0.081 65.97 0.013 27.66 0.190"),
    (dict(protocol="Round 2", format="QuaRot"), "27.44 0.484 26.38 0.235 10.72 0.245"),
], method="RateQuant", benchmark="WikiText-2", split="train", unit="%", kv_bits="2.5", notes="Measured on 16 calibration windows.", **setup)
coverage("Main-body Tables 1–3. KV bits indicate nominal budgets, which KVTuner may undershoot. LongBench scores are equal-weight averages across the three models. Excludes figures and appendices.")
