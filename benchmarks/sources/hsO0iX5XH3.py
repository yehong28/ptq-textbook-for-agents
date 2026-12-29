# Quantizing Looped Transformers: Feedback Exposure and Calibration Blindness
table(5, "Table 1", [dict(metric=m) for m in ["Dimension", "1-step rank", "1-step %", "32-step rank", "Gain"]], [
    (dict(method="Adapter"), "10,560 43 0.41 335 7.8"),
    (dict(method="Core Wqkv (avg)"), "5,280 ∼1,050 20 ∼1,450 1.3"),
    (dict(method="mlp.proj (block 3)"), "17,920 65 0.36 89 1.4"),
], model="Huginn-3.5B", benchmark="GSM8K", protocol="Thresholded Hessian rank at 10⁻³ λmax, 50 prompts")
def recovery(base):
    methods = [dict(method=m, format="INT4", weight_bits="4", group_size="128") for m in ["RTN", "1-step", "N-step"]]
    return [dict(method="Base", format=base)] + methods + [dict(method="N-step", metric="Gap closed", unit="%", direction="higher")]


table(8, "Table 2", recovery("bf16"), [
    (dict(model="Huginn 3.5B", calibration="32 steps", notes="No rotation"), "34.9 27.9 26.9 35.0 102"),
    (dict(model="R-Llama 1.4B", calibration="32 steps"), "50.2 39.5 40.3 45.3 54"),
], benchmark="GSM8K", metric="exact match", unit="%", direction="higher", protocol="Full GSM8K, simulated grouped INT4")
ppl = dict(benchmark="WikiText-2", metric="perplexity", direction="lower", protocol="Full WikiText-2, simulated grouped INT4")
table(8, "Table 2", recovery("bf16"), [
    (dict(model="Ouro 1.4B", calibration="4 steps"), "11.51 14.38 14.67 12.97 49"),
    (dict(model="Ouro 2.6B", calibration="4 steps"), "10.10 11.94 13.61 11.62 17"),
    (dict(model="LoopFormer 278M", calibration="8 steps"), "31.80 35.10 45.91 34.08 31"),
    (dict(model="PonderPythia 2.8B", calibration="4 steps"), "11.75 12.61 12.51 12.24 43"),
    (dict(model="Nanbeige4.2-3B-Base", calibration="2 steps"), "10.50 13.13 13.23 11.59 58"),
], **ppl)
table(8, "Table 2", recovery("f32"), [
    (dict(model="Parcae 140M", calibration="8 steps"), "38.46 46.08 41.49 39.21 90"),
    (dict(model="Parcae 1.3B", calibration="8 steps"), "19.57 51.30 27.35 20.84 96"),
], **ppl)
coverage("Main-body Tables 1–2. Table 2 uses the printed precision for each checkpoint and gap closure percentages from unrounded values. Excludes text-only kernel measurements, figures and appendices.")
