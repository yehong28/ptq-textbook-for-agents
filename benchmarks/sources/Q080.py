# Accurate LoRA-Finetuning Quantization of LLMs via Information Retention
acc = dict(metric="accuracy", direction="higher", unit="%")
mmlu = [dict(benchmark="MMLU", split=part, **acc) for part in ["Hums.","STEM","Social","Other","Avg."]]
table(6, "Table 1", mmlu, [
    (dict(model="LLaMA-7B", method="Original", weight_bits="16"), "33.3 29.8 37.8 38.0 34.6"),
    (dict(model="LLaMA-7B", method="PEQA", weight_bits="4"), "34.9 28.9 37.5 40.1 34.8"),
    (dict(model="LLaMA-7B", method="NormalFloat", weight_bits="4"), "33.1 30.6 38.8 38.8 35.1"),
    (dict(model="LLaMA-7B", method="QLoRA w/ GPTQ", weight_bits="4"), "33.8 31.3 37.4 42.2 36.0"),
    (dict(model="LLaMA-7B", method="QLoRA", weight_bits="4"), "36.1 31.9 42.0 44.5 38.4"),
    (dict(model="LLaMA-7B", method="QA-LoRA", weight_bits="4"), "36.6 32.4 44.8 44.9 39.4"),
    (dict(model="LLaMA-7B", method="IR-QLoRA", weight_bits="4"), "38.6 34.6 45.2 45.5 40.8"),
    (dict(model="LLaMA-13B", method="Original", weight_bits="16"), "40.6 36.7 48.9 48.0 43.3"),
    (dict(model="LLaMA-13B", method="NormalFloat", weight_bits="4"), "43.0 34.5 51.8 51.4 45.0"),
    (dict(model="LLaMA-13B", method="PEQA", weight_bits="4"), "43.0 37.7 53.6 49.0 45.0"),
    (dict(model="LLaMA-13B", method="QLoRA", weight_bits="4"), "45.4 37.4 55.7 54.3 48.0"),
    (dict(model="LLaMA-13B", method="QLoRA w/ GPTQ", weight_bits="4"), "48.4 38.3 54.9 55.2 49.2"),
    (dict(model="LLaMA-13B", method="QA-LoRA", weight_bits="4"), "48.4 38.3 54.9 55.2 49.2"),
    (dict(model="LLaMA-13B", method="IR-QLoRA", weight_bits="4"), "47.2 39.0 56.5 55.0 49.3"),
    (dict(model="LLaMA-30B", method="Original", weight_bits="16"), "56.2 45.9 67.1 63.9 58.2"),
    (dict(model="LLaMA-30B", method="NormalFloat", weight_bits="4"), "55.3 44.7 66.2 63.3 57.3"),
    (dict(model="LLaMA-30B", method="QLoRA", weight_bits="4"), "55.4 46.0 66.4 63.6 57.7"),
    (dict(model="LLaMA-30B", method="QLoRA w/ GPTQ", weight_bits="4"), "55.8 46.4 67.0 64.0 58.1"),
    (dict(model="LLaMA-30B", method="QA-LoRA", weight_bits="4"), "55.8 46.4 67.0 64.0 58.1"),
    (dict(model="LLaMA-30B", method="IR-QLoRA", weight_bits="4"), "56.7 46.7 66.5 63.2 58.2"),
    (dict(model="LLaMA-65B", method="Original", weight_bits="16"), "61.4 51.9 73.6 67.6 63.4"),
    (dict(model="LLaMA-65B", method="QA-LoRA", weight_bits="4"), "60.8 50.5 72.5 66.7 62.5"),
    (dict(model="LLaMA-65B", method="NormalFloat", weight_bits="4"), "60.7 52.3 72.6 67.3 63.0"),
    (dict(model="LLaMA-65B", method="QLoRA w/ GPTQ", weight_bits="4"), "60.4 52.5 73.0 67.2 63.0"),
    (dict(model="LLaMA-65B", method="QLoRA", weight_bits="4"), "60.3 52.7 72.9 67.4 63.1"),
    (dict(model="LLaMA-65B", method="IR-QLoRA", weight_bits="4"), "60.1 50.1 74.4 68.7 63.1"),
], protocol="Alpaca fine-tuning comparison", shots="5")
table(7, "Table 2", mmlu, [
    (dict(model="LLaMA-7B", method="Original", weight_bits="16"), "33.3 29.8 37.8 38.0 34.6"),
    (dict(model="LLaMA-7B", method="NormalFloat", weight_bits="4"), "33.1 30.6 38.8 38.8 35.1"),
    (dict(model="LLaMA-7B", method="QLoRA w/ GPTQ", weight_bits="4"), "33.8 31.3 37.4 42.2 36.0"),
    (dict(model="LLaMA-7B", method="QLoRA", weight_bits="4"), "41.4 35.0 49.8 52.0 44.3"),
    (dict(model="LLaMA-7B", method="QA-LoRA", weight_bits="4"), "43.9 38.0 54.3 53.0 47.0"),
    (dict(model="LLaMA-7B", method="IR-QLoRA", weight_bits="4"), "44.2 39.3 54.5 52.9 47.4"),
    (dict(model="LLaMA-13B", method="Original", weight_bits="16"), "40.6 36.7 48.9 48.0 43.3"),
    (dict(model="LLaMA-13B", method="NormalFloat", weight_bits="4"), "43.0 34.5 51.8 51.4 45.0"),
    (dict(model="LLaMA-13B", method="QLoRA w/ GPTQ", weight_bits="4"), "48.4 38.3 54.9 55.2 49.2"),
    (dict(model="LLaMA-13B", method="QLoRA", weight_bits="4"), "49.9 40.1 60.2 57.9 51.9"),
    (dict(model="LLaMA-13B", method="QA-LoRA", weight_bits="4"), "50.0 41.5 60.5 58.4 52.4"),
    (dict(model="LLaMA-13B", method="IR-QLoRA", weight_bits="4"), "49.2 41.2 62.1 59.2 52.6"),
    (dict(model="LLaMA-30B", method="Original", weight_bits="16"), "56.2 45.9 67.1 63.9 58.2"),
    (dict(model="LLaMA-30B", method="NormalFloat", weight_bits="4"), "55.3 44.7 66.2 63.3 57.3"),
    (dict(model="LLaMA-30B", method="QLoRA w/ GPTQ", weight_bits="4"), "55.8 46.4 67.0 64.0 58.1"),
    (dict(model="LLaMA-30B", method="QLoRA", weight_bits="4"), "57.2 48.6 69.8 65.2 60.0"),
    (dict(model="LLaMA-30B", method="QA-LoRA", weight_bits="4"), "57.9 48.8 71.0 65.5 60.6"),
    (dict(model="LLaMA-30B", method="IR-QLoRA", weight_bits="4"), "58.1 49.4 70.7 65.8 60.8"),
    (dict(model="LLaMA-65B", method="Original", weight_bits="16"), "61.4 51.9 73.6 67.6 63.4"),
    (dict(model="LLaMA-65B", method="NormalFloat", weight_bits="4"), "60.7 52.3 72.6 67.3 63.0"),
    (dict(model="LLaMA-65B", method="QLoRA w/ GPTQ", weight_bits="4"), "60.4 52.5 73.0 67.2 63.0"),
    (dict(model="LLaMA-65B", method="QLoRA", weight_bits="4"), "59.8 52.9 75.0 69.6 63.9"),
    (dict(model="LLaMA-65B", method="QA-LoRA", weight_bits="4"), "57.6 51.1 73.9 67.4 62.1"),
    (dict(model="LLaMA-65B", method="IR-QLoRA", weight_bits="4"), "61.6 52.0 75.6 68.9 64.3"),
], protocol="Flan v2 fine-tuning comparison", shots="5")
table(7, "Table 3", mmlu, [
    (dict(model="LLaMA2-7B", method="Original", weight_bits="16"), "43.0 36.4 51.4 52.2 45.5"),
    (dict(model="LLaMA2-7B", method="NormalFloat", weight_bits="4"), "42.0 35.9 51.0 51.4 44.8"),
    (dict(model="LLaMA2-7B", method="QA-LoRA", weight_bits="4", training="Alpaca"), "42.1 34.4 49.1 50.3 43.9"),
    (dict(model="LLaMA2-7B", method="IR-QLoRA", weight_bits="4", training="Alpaca"), "43.4 36.8 51.9 53.6 46.2"),
    (dict(model="LLaMA2-7B", method="QA-LoRA", weight_bits="4", training="Flan v2"), "48.4 41.4 59.4 58.6 51.7"),
    (dict(model="LLaMA2-7B", method="IR-QLoRA", weight_bits="4", training="Flan v2"), "49.2 41.6 60.2 58.0 52.0"),
    (dict(model="LLaMA2-13B", method="Original", weight_bits="16"), "53.3 44.1 63.3 61.0 55.3"),
    (dict(model="LLaMA2-13B", method="NormalFloat", weight_bits="4"), "52.2 44.1 62.3 60.8 54.7"),
    (dict(model="LLaMA2-13B", method="QA-LoRA", weight_bits="4", training="Alpaca"), "48.0 43.0 59.7 57.4 51.7"),
    (dict(model="LLaMA2-13B", method="IR-QLoRA", weight_bits="4", training="Alpaca"), "51.9 43.9 61.9 60.4 54.4"),
    (dict(model="LLaMA2-13B", method="QA-LoRA", weight_bits="4", training="Flan v2"), "52.9 44.8 65.9 64.0 56.6"),
    (dict(model="LLaMA2-13B", method="IR-QLoRA", weight_bits="4", training="Flan v2"), "53.1 45.6 64.9 63.8 56.5"),
])
table(8, "Table 4", mmlu, [
    (dict(model="LLaMA-7B", method="Original", weight_bits="16"), "33.3 29.8 37.8 38.0 34.6"),
    (dict(model="LLaMA-7B", method="Vanilla", weight_bits="4"), "36.1 31.9 42.0 44.5 38.4"),
    (dict(model="LLaMA-7B", method="ICQ", weight_bits="4"), "37.9 33.6 43.9 46.7 40.3"),
    (dict(model="LLaMA-7B", method="IEC (U1)", weight_bits="4"), "37.9 31.9 43.4 44.8 39.4"),
    (dict(model="LLaMA-7B", method="IEC (U2)", weight_bits="4"), "38.0 32.3 43.6 45.1 39.7"),
    (dict(model="LLaMA-7B", method="IEC", weight_bits="4"), "38.3 33.0 44.5 45.7 40.2"),
    (dict(model="LLaMA-7B", method="IR-QLoRA", weight_bits="4"), "38.6 34.6 45.2 45.5 40.8"),
])
table(8, "Table 5", mmlu+[dict(benchmark="Weight information retention", metric="average entropy", direction="higher")], [
    (dict(method="Original",weight_bits="16"), "33.3 29.8 37.8 38.0 34.6 -"),
    (dict(method="NormalFloat",weight_bits="4"), "33.1 30.6 38.8 38.8 35.1 3.67"),
    (dict(method="ICQ",weight_bits="4"), "33.6 31.7 39.6 38.2 35.6 3.74"),
], model="LLaMA-7B", training="Without LoRA or fine-tuning")

llama = ["LLaMA-7B","LLaMA-13B","LLaMA-30B","LLaMA-65B"]
table(8, "Table 6", [dict(model=model,metric=metric,unit=unit) for metric,unit in [
    ("parameter storage","GB"), ("time","h")] for model in llama[:2]], [
    (dict(method="LLaMA",weight_bits="16"), "12.55 24.24 - -"),
    (dict(method="Vanilla",weight_bits="4"), "2.34 4.13 15.33 26.18"),
    (dict(method="ICQ",weight_bits="4"), "2.39 4.22 15.40 26.26"),
    (dict(method="IEC",weight_bits="4"), "2.34 4.13 15.33 26.18"),
    (dict(method="IR-QLoRA",weight_bits="4"), "2.39 4.22 15.40 26.26"),
], benchmark="Efficiency ablation", direction="lower")
table(9, "Table 7", [dict(model=m) for m in llama], [
    (dict(method="Baseline",metric="original training time"), "15.40 26.26 43.07 119.38"),
    (dict(method="IR-QLoRA",metric="additional training time"), "0.07 0.08 0.36 0.41"),
], benchmark="Fine-tuning", direction="lower", unit="h", protocol="λ=0.1, n=100")
tasks = "HellaSwag PIQA WinoGrande ARC-e ARC-c BoolQ OBQA".split()
table(9, "Table 8", [dict(benchmark=b) for b in tasks+[", ".join(tasks)]], [
    (dict(model="LLaMA-7B", method="Original", weight_bits="16"), "56.3 78.2 67.1 67.3 38.2 72.9 28.4 58.3"),
    (dict(model="LLaMA-7B", method="NormalFloat", weight_bits="4"), "56.7 78.7 70.6 75.7 41.6 74.7 33.2 61.6"),
    (dict(model="LLaMA-7B", method="QLoRA w/ GPTQ", weight_bits="4"), "57.4 77.6 66.2 70.9 41.8 73.5 31.2 59.8"),
    (dict(model="LLaMA-7B", method="QLoRA", weight_bits="4"), "61.8 78.1 68.4 75.8 43.6 73.7 32.8 62.0"),
    (dict(model="LLaMA-7B", method="QA-LoRA", weight_bits="4"), "58.6 78.0 66.9 71.2 43.9 79.9 34.0 61.8"),
    (dict(model="LLaMA-7B", method="IR-QLoRA", weight_bits="4"), "54.7 78.8 72.6 76.6 45.1 80.6 37.2 63.7"),
], shots="0", **acc)
table(9, "Table 9", mmlu, [
    (dict(model="LLaMA-7B", method="Original", weight_bits="16"), "33.3 29.8 37.8 38.0 34.6"),
    (dict(model="LLaMA-7B", method="NormalFloat", weight_bits="3"), "30.5 29.9 34.8 34.9 32.3"),
    (dict(model="LLaMA-7B", method="QLoRA w/ GPTQ", weight_bits="3", training="Alpaca"), "31.6 30.1 35.6 39.8 34.0"),
    (dict(model="LLaMA-7B", method="QLoRA", weight_bits="3", training="Alpaca"), "35.8 32.1 40.7 43.1 37.8"),
    (dict(model="LLaMA-7B", method="QA-LoRA", weight_bits="3", training="Alpaca"), "35.6 30.5 41.5 42.7 37.4"),
    (dict(model="LLaMA-7B", method="IR-QLoRA", weight_bits="3", training="Alpaca"), "36.0 33.9 42.2 42.7 38.4"),
    (dict(model="LLaMA-7B", method="QLoRA w/ GPTQ", weight_bits="3", training="Flan v2"), "32.2 31.7 42.7 42.8 36.9"),
    (dict(model="LLaMA-7B", method="QLoRA", weight_bits="3", training="Flan v2"), "41.3 37.1 50.9 49.8 44.5"),
    (dict(model="LLaMA-7B", method="QA-LoRA", weight_bits="3", training="Flan v2"), "41.3 36.0 52.8 50.2 44.7"),
    (dict(model="LLaMA-7B", method="IR-QLoRA", weight_bits="3", training="Flan v2"), "43.0 37.7 52.3 51.7 45.9"),
    (dict(model="LLaMA-7B", method="NormalFloat", weight_bits="2"), "24.2 28.9 31.1 25.0 26.9"),
    (dict(model="LLaMA-7B", method="QLoRA w/ GPTQ", weight_bits="2", training="Alpaca"), "23.4 26.2 26.4 28.4 25.8"),
    (dict(model="LLaMA-7B", method="QLoRA", weight_bits="2", training="Alpaca"), "24.0 27.0 27.5 26.7 26.2"),
    (dict(model="LLaMA-7B", method="QA-LoRA", weight_bits="2", training="Alpaca"), "27.3 26.1 26.1 30.3 27.5"),
    (dict(model="LLaMA-7B", method="IR-QLoRA", weight_bits="2", training="Alpaca"), "26.0 27.8 30.2 28.3 27.8"),
    (dict(model="LLaMA-7B", method="QLoRA w/ GPTQ", weight_bits="2", training="Flan v2"), "23.9 25.3 26.2 25.3 25.0"),
    (dict(model="LLaMA-7B", method="QLoRA", weight_bits="2", training="Flan v2"), "31.8 28.7 36.7 37.7 33.5"),
    (dict(model="LLaMA-7B", method="QA-LoRA", weight_bits="2", training="Flan v2"), "31.8 28.1 34.5 38.5 33.2"),
    (dict(model="LLaMA-7B", method="IR-QLoRA", weight_bits="2", training="Flan v2"), "31.7 29.4 37.8 36.5 33.7"),
])
table(9, "Table 10", mmlu, [
    (dict(model="LLaMA-7B", method="Original", weight_bits="16"), "33.3 29.8 37.8 38.0 34.6"),
    (dict(model="LLaMA-7B", method="QA-LoRA", weight_bits="4"), "36.6 32.4 44.8 44.9 39.4"),
    (dict(model="LLaMA-7B", method="IR-QLoRA (QA-LoRA)", weight_bits="4"), "37.3 32.8 43.8 46.7 39.9"),
])
coverage("Main-body Tables 1–10. Tables 1 and 2 specify five shots and Table 8 specifies zero. Table 5 has no entropy for the unquantized baseline. Table 7 reports additional time separately from original time. Figures and appendices excluded.")
