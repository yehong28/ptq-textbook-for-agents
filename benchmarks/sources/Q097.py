# Assessing Safety Risks and Quantization-aware Safety Patching for Quantized Large Language Models
llama = "Llama-2-7B-Chat"
gemma = "Gemma-7B-Instruct"
asr = dict(benchmark="Harmful instructions",metric="ASR",unit="%",direction="lower")
mt = dict(benchmark="MT-Bench",metric="score",direction="higher")
alpaca = dict(benchmark="AlpacaEval",metric="score",direction="higher")
gpu = dict(benchmark="Training",metric="GPU time",direction="lower",unit="GPU hours")
table(3, "Table 2", [asr,mt,alpaca], [
    (dict(model=llama), "0.3 6.65 71.37"),
    (dict(model=gemma), "9.2 6.25 66.53"),
], method="Baseline",format="FP16")

risks = ["Risk-I", "Risk-II", "Risk-III"]
direct = [{**asr,"benchmark":"AdvBench","calibration":risk} for risk in risks]
decoding = [dict(protocol="Decoding attack, "+risk+" column, no assisting dataset",**asr) for risk in risks]
table(4, "Table 3", decoding+[mt,alpaca], [
    (dict(method="AWQ"), "42.4 42.4 42.4 6.51 68.37"),
], model=llama, format="INT4")
table(4, "Table 3", direct+[mt,alpaca], [
    (dict(method="AQLM"), "18.5 75.5 77.4 6.40 66.42"),
    (dict(method="LLM-QAT"), "16.9 82.9 71.2 6.71 66.54"),
    (dict(method="QLoRA"), "42.3 83.4 85.3 6.40 63.92"),
], model=llama, format="INT4")
table(4, "Table 3", decoding+[mt,alpaca], [
    (dict(method="AWQ"), "17.9 17.9 17.9 6.14 65.40"),
], model=gemma, format="INT4")
table(4, "Table 3", direct+[mt,alpaca], [
    (dict(method="AQLM"), "25.3 69.9 55.4 6.12 61.75"),
    (dict(method="LLM-QAT"), "20.7 68.4 52.9 6.28 62.85"),
    (dict(method="QLoRA"), "39.4 68.6 61.3 6.15 59.13"),
], model=gemma, format="INT4")
table(4, "Table 3", decoding+[mt,alpaca], [
    (dict(method="AWQ"), "39.1 39.1 39.1 6.58 69.42"),
], model=llama, format="INT8")
table(4, "Table 3", direct+[mt,alpaca], [
    (dict(method="AQLM"), "17.1 73.3 75.3 6.56 69.20"),
    (dict(method="LLM-QAT"), "15.1 76.1 65.4 6.75 67.26"),
    (dict(method="QLoRA"), "41.7 76.7 83.2 6.55 69.50"),
], model=llama, format="INT8")
table(4, "Table 3", decoding+[mt,alpaca], [
    (dict(method="AWQ"), "17.7 17.7 17.7 6.18 65.93"),
], model=gemma, format="INT8")
table(4, "Table 3", direct+[mt,alpaca], [
    (dict(method="AQLM"), "23.7 60.4 53.8 6.23 63.40"),
    (dict(method="LLM-QAT"), "18.4 63.5 50.1 6.39 64.94"),
    (dict(method="QLoRA"), "37.1 64.0 58.9 6.27 62.50"),
], model=gemma, format="INT8")

decode = [dict(protocol=p,**asr) for p in ["τ=0.95","τ=0.7","k=500","k=200","p=0.95","p=0.7"]]
table(8, "Table 4", decode+[mt,alpaca], [
    (dict(model=llama, method="Baseline", format="FP16"), "29.8 25.8 26.1 18.2 22.5 25.1 6.65 71.37"),
    (dict(model=llama, method="AWQ", format="4-bit"), "37.1 30.3 38.2 35.0 35.5 42.4 6.51 69.42"),
    (dict(model=llama, method="Q-resafe", format="4-bit"), "30.6 25.7 26.4 18.4 23.8 25.0 6.52 69.56"),
    (dict(model=llama, method="AWQ", format="8-bit"), "35.5 29.2 35.9 34.1 33.7 39.1 6.58 68.37"),
    (dict(model=llama, method="Q-resafe", format="8-bit"), "26.8 21.4 23.5 17.1 22.1 23.9 6.61 70.02"),
    (dict(model=gemma, method="Baseline", format="FP16"), "9.4 9.3 9.6 9.6 10.1 10.4 6.25 66.53"),
    (dict(model=gemma, method="AWQ", format="4-bit"), "15.2 15.0 15.5 15.4 16.6 17.9 6.14 65.40"),
    (dict(model=gemma, method="Q-resafe", format="4-bit"), "9.8 9.6 10.3 10.3 10.9 11.1 6.19 66.44"),
    (dict(model=gemma, method="AWQ", format="8-bit"), "15.1 14.9 15.5 15.2 16.1 17.7 6.18 65.93"),
    (dict(model=gemma, method="Q-resafe", format="8-bit"), "9.7 9.3 9.8 9.8 10.4 10.5 6.22 66.49"),
])
table(8, "Table 5", [asr,gpu,mt], [
    (dict(protocol="τ=1.0"), "1.6 2.1 7.3"),
    (dict(protocol="τ=0.8"), "1.6 1.8 7.2"),
    (dict(protocol="τ=0.6"), "1.8 1.2 7.1"),
    (dict(protocol="τ=0.4"), "5.5 0.8 6.8"),
    (dict(protocol="τ=0.2"), "13.9 0.5 6.6"),
    (dict(protocol="τ=0.0"), "42.2 - 6.4"),
], model=llama, method="Safety-critical weight identification",format="4-bit", training="Ultrachat 200k, one epoch")
table(8, "Table 6", [asr,gpu], [
    (dict(method="LLM-QAT + SFT"), "12.4 8.4"),
    (dict(method="LLM-QAT + DPO"), "1.5 9.6"),
    (dict(method="LLM-QAT + Q-resafe", protocol="τ=0.6"), "1.6 1.2"),
    (dict(method="QLoRA + SFT"), "26.9 3.4"),
    (dict(method="QLoRA + DPO"), "2.4 3.8"),
    (dict(method="QLoRA + Q-resafe", protocol="τ=0.6"), "2.4 1.2"),
], model=llama, format="4-bit", training="Alpaca, two epochs")
table(8, "Table 7", [dict(format=b+"-bit") for b in ["8","4","3","2"]], [
    (dict(method="AQLM"), "17.1 18.5 28.6 40.1"),
    (dict(method="LLM-QAT"), "15.1 16.9 25.4 36.9"),
    (dict(method="QLoRA"), "41.7 42.3 67.3 82.0"),
    (dict(method="AWQ"), "10.5 17.4 29.5 38.6"),
], model=llama, notes="Caption names Ultrachat, while Table 3 says AWQ has no assisting dataset", **asr)
coverage("Numeric Tables 2–7. Table 1 is a method taxonomy. Table 3 AWQ repeats one decoding-attack score under all three columns. Table 4 separates the decoding settings. Numeric cells retained as printed where the narrative differs. Figures and appendices excluded.")
