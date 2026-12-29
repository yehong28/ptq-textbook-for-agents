# R8W4EfG54g  Under review as a conference paper at ICLR 2027

table(6, "Table 1", [
    {"model":"LLaMA-2 7B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2 7B","benchmark":"Nine tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-2 13B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2 13B","benchmark":"Nine tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-3 8B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3 8B","benchmark":"Nine tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-3.2 1B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3.2 1B","benchmark":"Nine tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-3.2 3B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-3.2 3B","benchmark":"Nine tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
    {"model":"LLaMA-2 70B","benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"model":"LLaMA-2 70B","benchmark":"Nine tasks","metric":"Average accuracy","unit":"%","direction":"higher","shots":"0"},
], [
    ({"method":"FP16†","weight_bits":"16","activation_bits":"16","kv_bits":"16"}, "5.47 65.08 4.88 67.77 6.13 68.05 9.76 55.75 7.81 63.44 3.32 71.59"),
    ({"method":"QuaRot†","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "6.12 62.03 5.37 65.25 7.82 62.90 14.59 46.81 9.99 57.22 3.80 70.30"),
    ({"method":"SpinQuant†","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "5.98 61.60 5.30 65.58 7.50 64.53 13.52 48.35 9.46 56.78 3.61 70.57"),
    ({"method":"OSTQuant†","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "5.95 62.32 5.28 65.41 7.42 64.35 13.23 48.80 9.27 58.67 3.59 70.84"),
    ({"method":"FlatQuant†","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "6.08 61.97 5.32 65.04 7.73 62.72 13.63 48.20 9.57 58.06 – –"),
    ({"method":"ReSpinQuant†","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "5.74 62.49 5.13 65.82 7.24 64.65 13.03 49.57 9.06 58.84 – –"),
    ({"method":"OptQuant","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "5.72 63.76 5.07 66.68 6.90 67.09 11.73 51.96 8.60 61.13 3.48 71.32"),
    ({"method":"QuaRot†","weight_bits":"3","activation_bits":"3","kv_bits":"3"}, "19.26 40.94 12.78 43.67 98.04 33.95 812.5 32.07 172.3 32.94 – –"),
    ({"method":"SpinQuant†","weight_bits":"3","activation_bits":"3","kv_bits":"3"}, "9.69 49.15 7.36 55.10 15.07 48.77 69.70 35.02 21.05 42.16 – –"),
    ({"method":"OSTQuant†","weight_bits":"3","activation_bits":"3","kv_bits":"3"}, "9.53 48.44 7.10 56.36 14.29 47.34 59.71 35.71 21.27 41.16 – –"),
    ({"method":"FlatQuant†","weight_bits":"3","activation_bits":"3","kv_bits":"3"}, "13.32 45.43 9.27 50.95 133.5 33.81 543.7 32.41 84.47 34.13 – –"),
    ({"method":"ReSpinQuant†","weight_bits":"3","activation_bits":"3","kv_bits":"3"}, "8.57 50.14 6.91 56.58 13.09 50.74 49.90 36.65 18.61 43.63 – –"),
    ({"method":"OptQuant","weight_bits":"3","activation_bits":"3","kv_bits":"3"}, "6.93 57.86 5.99 62.76 10.68 55.45 37.24 39.02 14.80 49.04 4.03 69.19"),
],
    notes="† denotes cited results. Table 1 marks OptQuant W3A3KV3 on LLaMA-2 70B with ‡. See the source for differences in evaluation and cache granularity.")

table(7, "Table 2", [
    {"benchmark":"WikiText-2","metric":"Perplexity","direction":"lower"},
    {"benchmark":"C4","metric":"Perplexity","direction":"lower"},
    {"benchmark":"PIQA","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-Easy","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"ARC-Challenge","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"WinoGrande","metric":"Accuracy","unit":"%","direction":"higher"},
    {"benchmark":"Four tasks","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"FP16 †","weight_bits":"16","activation_bits":"16"}, "6.10 9.20 79.9 80.1 50.4 72.8 70.8"),
    ({"method":"FP16 (ours)","weight_bits":"16","activation_bits":"16"}, "6.14 9.47 80.5 77.6 53.9 73.5 71.4"),
    ({"method":"QuIP †","weight_bits":"4","activation_bits":"16"}, "6.50 11.10 78.2 78.2 47.4 73.2 69.2"),
    ({"method":"OSAQ+QuIP †","weight_bits":"4","activation_bits":"16"}, "– – 78.8 78.9 48.0 73.1 69.7"),
    ({"method":"OptQuant","weight_bits":"4","activation_bits":"16"}, "6.40 10.12 80.0 77.9 51.7 76.1 71.4"),
    ({"method":"AWQ †","weight_bits":"3","activation_bits":"16","group_size":"128"}, "8.20 11.60 77.7 74.0 43.2 72.1 66.8"),
    ({"method":"OSAQ+AWQ †","weight_bits":"3","activation_bits":"16","group_size":"128"}, "7.96 11.40 78.2 75.1 43.9 72.4 67.4"),
    ({"method":"GPTQ †","weight_bits":"3","activation_bits":"16","group_size":"128"}, "8.20 13.70 74.9 70.5 37.7 71.1 63.6"),
    ({"method":"OSAQ+GPTQ †","weight_bits":"3","activation_bits":"16","group_size":"128"}, "7.98 13.40 76.4 72.2 39.7 72.3 65.2"),
    ({"method":"OptQuant","weight_bits":"3","activation_bits":"16","group_size":"128"}, "7.10 11.99 78.0 75.1 49.3 72.1 68.6"),
    ({"method":"QuIP †","weight_bits":"3","activation_bits":"16"}, "7.50 11.30 76.8 72.9 41.0 72.5 65.8"),
    ({"method":"OSAQ+QuIP †","weight_bits":"3","activation_bits":"16"}, "7.43 10.80 77.6 73.5 41.6 72.7 66.4"),
    ({"method":"OptQuant","weight_bits":"3","activation_bits":"16"}, "7.17 12.11 78.5 77.6 49.8 71.6 69.4"),
    ({"method":"GPTQ †","weight_bits":"2","activation_bits":"16","group_size":"128"}, "210.00 41000 53.9 28.8 19.9 50.5 38.3"),
    ({"method":"OSAQ+GPTQ †","weight_bits":"2","activation_bits":"16","group_size":"128"}, "63.80 352.00 58.1 38.6 25.8 54.9 44.4"),
    ({"method":"OSAQ+GPTQ-cd †","weight_bits":"2","activation_bits":"16","group_size":"128"}, "26.10 62.00 64.6 44.2 37.7 60.4 51.7"),
    ({"method":"OptQuant","weight_bits":"2","activation_bits":"16","group_size":"128"}, "12.60 28.14 67.6 55.2 33.7 63.5 55.0"),
],
    model="LLaMA-3-8B",
    notes="† denotes OSAQ results. FP16 C4 perplexity differs between harnesses, so compare within each reference.")

table(8, "Table 3", [
    {"method":"FP16","kv_bits":"16"},
    {"method":"TurboQ.","kv_bits":"3"},
    {"method":"OptQuant","kv_bits":"3"},
], [
    ({"benchmark":"NarrativeQA","metric":"F1","direction":"higher"}, "20.75 13.30 18.67"),
    ({"benchmark":"Qasper","metric":"F1","direction":"higher"}, "14.79 12.52 14.61"),
    ({"benchmark":"MultiFieldQA-en","metric":"F1","direction":"higher"}, "27.20 21.73 25.84"),
    ({"benchmark":"HotpotQA","metric":"F1","direction":"higher"}, "16.90 12.98 14.69"),
    ({"benchmark":"2WikiMQA","metric":"F1","direction":"higher"}, "16.40 13.30 15.85"),
    ({"benchmark":"GovReport","metric":"ROUGE-L","direction":"higher"}, "21.01 18.04 20.48"),
    ({"benchmark":"MultiNews","metric":"ROUGE-L","direction":"higher"}, "14.72 10.88 14.22"),
],
    model="Llama-3.1-8B-Instruct",
    benchmark_version="LongBench")

table(8, "Table 4", [
    {"benchmark":"MMLU","metric":"Accuracy","unit":"%","direction":"higher","shots":"0"},
    {"benchmark":"GSM8K","metric":"Accuracy","unit":"%","direction":"higher","shots":"5"},
], [
    ({"method":"FP16","weight_bits":"16","activation_bits":"16","kv_bits":"16"}, "41.81 13.8"),
    ({"method":"RTN","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "23.28 0.0"),
    ({"method":"OptQuant","weight_bits":"4","activation_bits":"4","kv_bits":"4"}, "38.11 N/A"),
],
    model="LLaMA-2-7B")

coverage("Tables 1–4 include joint and weight-only comparisons, LongBench by task and reasoning. The paper does not report OptQuant GSM8K in Table 4. Retention ratios and appendix studies are excluded.")
