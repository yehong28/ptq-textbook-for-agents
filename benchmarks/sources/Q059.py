# SmoothQuant: Accurate and Efficient Post-Training Quantization for Large Language Models
four = "WinoGrande, HellaSwag, PIQA, LAMBADA"
fp = dict(method="FP16", format="FP16", weight_bits="16", activation_bits="16")
w8 = dict(weight_bits="8", activation_bits="8", format="INT8")
acc = dict(metric="accuracy", direction="higher", unit="%")
ppl = dict(metric="perplexity", direction="lower")
avg = dict(metric="average accuracy", direction="higher", unit="%")
table(3, "Table 1", [dict(model="OPT-"+m) for m in ["6.7B","13B","30B","66B","175B"]], [
    (fp, "64.9 65.6 67.9 69.5 71.6"),
    (dict(method="INT8 per-tensor", activation_bits="8"), "39.9 33.0 32.8 33.1 32.3"),
    (dict(method="INT8 per-token", activation_bits="8"), "42.5 33.0 33.1 32.9 31.7"),
    (dict(method="INT8 per-channel", activation_bits="8"), "64.8 65.6 68.0 69.4 71.4"),
], benchmark=four, **avg)

# Table 2 gives the schemes for Tables 3 to 5.
spec = [
    fp,
    dict(method="W8A8", notes="Per-tensor weights and dynamic per-tensor activations", **w8),
    dict(method="ZeroQuant", notes="Group-wise weights and dynamic per-token activations", **w8),
    dict(method="LLM.int8()", mixed_precision="FP16 outliers", **w8),
    dict(method="Outlier Suppression", notes="Per-tensor weights and static per-tensor activations", **w8),
    dict(method="SmoothQuant-O1", calibration="512 random sentences from the Pile", notes="Dynamic per-token activation quantization", **w8),
    dict(method="SmoothQuant-O2", calibration="512 random sentences from the Pile", notes="Dynamic per-tensor activation quantization", **w8),
    dict(method="SmoothQuant-O3", calibration="512 random sentences from the Pile", notes="Static per-tensor activation quantization", **w8),
]
tasks = ["LAMBADA","HellaSwag","PIQA","WinoGrande","OpenBookQA","RTE","COPA"]
wiki = dict(benchmark="WikiText", **ppl)
table(6, "Table 3", [dict(benchmark=b, shots="0", **acc) for b in tasks] + [
    dict(benchmark=", ".join(tasks), shots="0", **avg), wiki
], [
    (spec[0], "74.7 59.3 79.7 72.6 34.0 59.9 88.0 66.9 10.99"),
    (spec[1], "0.0 25.6 53.4 50.3 14.0 49.5 56.0 35.5 93080"),
    (spec[2], "0.0 26.0 51.7 49.3 17.8 50.9 55.0 35.8 84648"),
    (spec[3], "74.7 59.2 79.7 72.1 34.2 60.3 87.0 66.7 11.10"),
    (spec[4], "0.00 25.8 52.5 48.6 16.6 53.4 55.0 36.0 96151"),
    (spec[5], "74.7 59.2 79.7 71.2 33.4 58.1 89.0 66.5 11.11"),
    (spec[6], "75.0 59.0 79.2 71.2 33.0 59.6 88.0 66.4 11.14"),
    (spec[7], "74.6 58.9 79.7 71.2 33.4 59.9 90.0 66.8 11.17"),
], model="OPT-175B", evaluator="lm-eval-harness")
table(6, "Table 4", [
    dict(model="OPT-175B", benchmark=four, evaluator="lm-eval-harness", shots="0"),
    dict(model="BLOOM-176B", benchmark=four, evaluator="lm-eval-harness", shots="0"),
    dict(model="GLM-130B", benchmark="LAMBADA, MMLU, MNLI, QNLI", evaluator="GLM-130B official repository"),
], [
    (spec[0], "71.6 68.2 73.8"),
    (spec[1], "32.3 64.2 26.9"),
    (spec[2], "31.7 67.4 26.7"),
    (spec[3], "71.4 68.0 73.8"),
    (spec[4], "31.7 54.1 63.5"),
    (spec[5], "71.2 68.3 73.7"),
    (spec[6], "71.1 68.4 72.5"),
    (spec[7], "71.1 67.4 72.8"),
], **avg)
table(7, "Table 5", [dict(benchmark="LAMBADA", **acc), wiki], [
    (spec[0], "69.12 14.26"),
    (spec[1], "4.21 576.53"),
    (spec[2], "5.12 455.12"),
    (spec[3], "69.14 14.27"),
    (spec[4], "0.00 9485.62"),
    (spec[7], "69.77 14.37"),
], model="OPT-IML-30B")
table(7, "Table 6", [dict(model="LLaMA-"+m) for m in ["7B","13B","30B","65B"]], [
    (fp, "11.51 10.05 7.53 6.17"),
    (dict(method="W8A8 SmoothQuant", notes="Per-token activation quantization with α=0.8", **w8), "11.56 10.08 7.56 6.20"),
], benchmark="WikiText-2", **ppl)

lat = dict(metric="latency", direction="lower", unit="ms")
mem = dict(metric="memory", direction="lower", unit="GB")
sq = dict(method="SmoothQuant-O3", **w8)
table(8, "Table 7", [
    {**fp, **lat}, {**sq, **lat}, dict(metric="speedup", unit="×", direction="higher", **sq),
    {**fp, **mem}, {**sq, **mem}, dict(metric="memory saving", unit="×", direction="higher", **sq),
], [
    (dict(model="OPT-30B", hardware="1 GPU", protocol="Batch 1, sequence length 512"), "422 314 1.35 57 30 1.91"),
    (dict(model="OPT-30B", hardware="1 GPU", protocol="Batch 1, sequence length 1024"), "559 440 1.27 58 31 1.87"),
    (dict(model="OPT-30B", hardware="1 GPU", protocol="Batch 16, sequence length 512"), "2488 1753 1.42 69 44 1.59"),
    (dict(model="OPT-30B", hardware="1 GPU", protocol="Batch 16, sequence length 1024"), "OOM 3947 - OOM 61 -"),
    (dict(model="OPT-175B", hardware="8 GPUs", protocol="Batch 1, sequence length 512"), "426 359 1.19 44 23 1.87"),
    (dict(model="OPT-175B", hardware="8 GPUs", protocol="Batch 1, sequence length 1024"), "571 475 1.20 44 24 1.85"),
    (dict(model="OPT-175B", hardware="8 GPUs", protocol="Batch 16, sequence length 512"), "2212 1628 1.36 50 30 1.67"),
    (dict(model="OPT-175B", hardware="8 GPUs", protocol="Batch 16, sequence length 1024"), "4133 3231 1.28 56 37 1.52"),
], benchmark="Autoregressive decoding")
mt = dict(method="SmoothQuant", **w8)
table(8, "Table 8", [dict(benchmark=b, **acc) for b in tasks[:4]] + [dict(benchmark=four, **avg)], [
    (fp, "76.6 62.1 81.0 72.9 73.1"),
    (mt, "77.2 60.4 80.7 74.1 73.1"),
], model="MT-NLG 530B")
table(8, "Table 9", [lat, mem], [
    (dict(protocol="Sequence length 128", hardware="16 GPUs", **fp), "232 1040"),
    (dict(protocol="Sequence length 128", hardware="8 GPUs", **mt), "253 527"),
    (dict(protocol="Sequence length 256", hardware="16 GPUs", **fp), "451 1054"),
    (dict(protocol="Sequence length 256", hardware="8 GPUs", **mt), "434 533"),
    (dict(protocol="Sequence length 512", hardware="16 GPUs", **fp), "838 1068"),
    (dict(protocol="Sequence length 512", hardware="8 GPUs", **mt), "839 545"),
    (dict(protocol="Sequence length 1024", hardware="16 GPUs", **fp), "1707 1095"),
    (dict(protocol="Sequence length 1024", hardware="8 GPUs", **mt), "1689 570"),
], model="MT-NLG 530B", benchmark="MT-NLG serving")
table(9, "Table 10", [
    dict(model="OPT-"+m, protocol="PyTorch, batch 4, sequence length "+s)
    for m in ["13B","30B"] for s in ["256","512"]
], [
    (spec[0], "152.6 296.3 343.0 659.9"),
    (spec[3], "237.1 371.5 387.9 654.9"),
    (spec[5], "124.5 243.3 246.7 490.7"),
    (spec[6], "120.5 235.1 240.2 478.3"),
    (spec[7], "112.1 223.1 227.6 458.4"),
], benchmark="GPU inference", **lat)
coverage("Inspected main-body Tables 1–10. All nine numeric tables included. Table 2 supplies settings. The asterisk on ZeroQuant LAMBADA is a footnote. Table 7 retains OOM and unavailable ratios. Figures, prose-only numbers and appendices excluded.")
