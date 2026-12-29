# SERQ: Saliency-Aware Low-Rank Error Reconstruction for LLM Quantization
names = ["LLaMA-2 7B", "LLaMA-2 70B", "LLaMA-3 8B", "LLaMA-3.2 1B", "LLaMA-3.2 3B", "Qwen-2.5-3B", "LLaMA-2 13B"]
ppl = dict(benchmark="WikiText2", metric="perplexity", direction="lower", split="test")
acc = dict(benchmark="PIQA, SIQA, ARC-Easy, ARC-Challenge, HellaSwag, Winogrande, BoolQ, OpenBookQA", metric="mean accuracy", shots="0", direction="higher")
mmlu = dict(benchmark="MMLU", metric="average accuracy", direction="higher")
fp = dict(method="FP16", weight_bits="16", activation_bits="16", effective_bits="16")
def models(*indices):
    return [dict(c, model=names[i]) for i in indices for c in (ppl, acc, mmlu)]

table(7, "Table 1", models(0, 1, 2), [
    (fp, "5.47 64.09 41.83 3.53 70.54 65.44 6.13 67.16 62.13"),
    (dict(method="LLM.int4()", activation_bits="8", effective_bits="dynamic"), "7.28 59.64 29.01 7.41e+3 49.71 43.56 10.82 60.86 46.72"),
    (dict(method="L2QER", activation_bits="8", effective_bits="4.35", group_size="128"), "5.83 63.35 39.4 3.55 69.78 64.45 7.16 65.68 57.81"),
    (dict(method="SERQ (RTN)", activation_bits="8", effective_bits="4.24", group_size="128"), "5.64 63.41 40.21 3.44 70.35 64.45 6.71 66.4 58.49"),
    (dict(method="SERQ (GPTQ)", activation_bits="8", effective_bits="4.24", group_size="128"), "5.59 63.04 40.29 3.43 70.31 64.62 6.52 66.23 60.25"),
    (dict(method="LLM.int4()", activation_bits="4", effective_bits="dynamic"), "6.32e+2 34.85 24.41 2.76e+4 39.77 23.67 4.87e+2 36.12 23.61"),
    (dict(method="L2QER", activation_bits="4", effective_bits="4.24", group_size="128"), "7.37 57.67 29.63 4.55 66.92 56.44 11.44 55.44 38.33"),
    (dict(method="L2QER-MXFP4", activation_bits="4", effective_bits="4.37", group_size="32"), "6.3 60.95 35.22 3.81 69.03 61.48 7.83 63.33 53.82"),
    (dict(method="SERQ (RTN)", activation_bits="4", effective_bits="4.24", group_size="128"), "6.03 61.77 38.03 3.65 69.68 63.15 8.07 62.49 51.84"),
    (dict(method="SERQ (GPTQ)", activation_bits="4", effective_bits="4.24", group_size="128"), "5.97 61.87 37.03 3.64 69.38 63.09 7.75 62.41 53.8"),
    (dict(method="SERQ-MXFP4", activation_bits="4", effective_bits="4.37", group_size="32"), "6.22 61.26 35.25 3.79 69.58 61.64 7.63 62.71 53.48"),
], weight_bits="4")
table(7, "Table 1", models(3, 4, 5), [
    (fp, "9.75 54.82 36.76 7.81 62.66 54.06 8.03 63.82 65.12"),
    (dict(method="LLM.int4()", activation_bits="8", effective_bits="dynamic"), "32.39 44.56 24.01 12.47 56.06 41.48 9.98e+5 35.59 25.52"),
    (dict(method="L2QER", activation_bits="8", effective_bits="4.35", group_size="128"), "12.06 50.97 31.23 8.78 60.36 51.24 12.25 54.71 26"),
    (dict(method="SERQ (RTN)", activation_bits="8", effective_bits="4.24", group_size="128"), "11.14 52.76 32.77 8.38 61.27 51.45 8.67 63.78 62.79"),
    (dict(method="SERQ (GPTQ)", activation_bits="8", effective_bits="4.24", group_size="128"), "10.45 53.93 27.1 8.18 61.54 50.24 8.36 63.7 63.25"),
    (dict(method="LLM.int4()", activation_bits="4", effective_bits="dynamic"), "1.7e+3 35.19 24.11 4.37e+2 35.77 23.5 8.51e+5 36.67 22.97"),
    (dict(method="L2QER", activation_bits="4", effective_bits="4.24", group_size="128"), "30.83 42.17 25.67 14.11 50.92 32.25 221.5 38.37 23.81"),
    (dict(method="L2QER-MXFP4", activation_bits="4", effective_bits="4.37", group_size="32"), "13.78 50.22 27.1 9.59 58.41 46.85 10.46 60.56 55.87"),
    (dict(method="SERQ (RTN)", activation_bits="4", effective_bits="4.24", group_size="128"), "13.57 50.15 29.11 9.43 58.4 46.36 9.66 61.24 59.52"),
    (dict(method="SERQ (GPTQ)", activation_bits="4", effective_bits="4.24", group_size="128"), "12.52 50.44 26.34 9.15 58.5 45.7 9.35 60.78 59.55"),
    (dict(method="SERQ-MXFP4", activation_bits="4", effective_bits="4.37", group_size="32"), "13.71 49.94 27.23 8.74 57.5 41.33 9.79 60.43 56.13"),
], weight_bits="4")
table(8, "Table 2", models(0, 6), [
    (fp, "5.47 64.09 41.83 4.88 66.53 52.04"),
    (dict(method="SmoothQ"), "1.51e+4 35.44 26.04 1.32e+4 34.53 23.85"),
    (dict(method="SmoothQ(g128)"), "7.49 57.15 30.4 6.31 61.28 39.83"),
    (dict(method="QuaRot"), "6.15 59.53 33.58 5.41 62.55 47.25"),
    (dict(method="SpinQuant"), "6.0 61 34.8 5.2 64.8 47.8"),
    (dict(method="SERQ"), "5.97 61.87 37.03 5.2 64.82 47.17"),
], weight_bits="4", activation_bits="4")
table(8, "Table 2", models(2, 3, 4), [
    (fp, "6.13 67.16 62.13 9.75 54.82 36.76 7.81 62.66 54.06"),
    (dict(method="SmoothQ"), "4.71e+5 36.34 25.17 1.53e+5 35.59 24.37 3.73e+4 35.72 23.41"),
    (dict(method="SmoothQ(g128)"), "17.26 48.97 29.3 69.22 40.04 24.43 53.33 44.17 27.31"),
    (dict(method="QuaRot"), "8.41 59.12 47.29 13.17 50.03 26.64 9.73 55.76 44.75"),
    (dict(method="SpinQuant"), "8.26 61.75 49.93 13.47 48.95 26.38 10.15 56.88 42.42"),
    (dict(method="SERQ"), "7.75 62.41 53.8 12.52 50.44 26.34 9.15 58.5 45.7"),
], weight_bits="4", activation_bits="4")

table(9, "Table 3", [
    dict(metric="TTFT", unit="ms"), dict(metric="TTFT speedup", unit="×", direction="higher"),
    dict(metric="peak memory", unit="GB"), dict(metric="memory saving", unit="×", direction="higher"),
    dict(metric="TPOT", unit="ms"), dict(metric="TPOT speedup", unit="×", direction="higher"),
], [
    (dict(method="FP16", protocol="Batch 1, input length 2k"), "132.38 1 17.44 1 18.44 1"),
    (dict(method="MXFP4", protocol="Batch 1, input length 2k"), "56.03 2.36 6.94 2.51 25.48 0.72"),
    (dict(method="SERQ-MXFP4", protocol="Batch 1, input length 2k"), "62.31 2.12 7.03 2.48 39.28 0.47"),
    (dict(method="FP16", protocol="Batch 8, input length 2k"), "1252.24 1 27.9 1 61.93 1"),
    (dict(method="only-MXFP4", protocol="Batch 8, input length 2k"), "542.58 2.31 17.4 1.6 54.49 1.14"),
    (dict(method="SERQ-MXFP4", protocol="Batch 8, input length 2k"), "587.17 2.13 17.48 1.6 57.08 1.08"),
    (dict(method="FP16", protocol="Batch 16, input length 2k"), "2515.08 1 39.85 1 114.24 1"),
    (dict(method="only-MXFP4", protocol="Batch 16, input length 2k"), "1113.06 2.26 29.35 1.36 100.71 1.13"),
    (dict(method="SERQ-MXFP4", protocol="Batch 16, input length 2k"), "1206.69 2.08 29.44 1.35 103.27 1.11"),
    (dict(method="FP16", protocol="Batch 32, input length 2k"), "4987.05 1 63.76 1 218.01 1"),
    (dict(method="only-MXFP4", protocol="Batch 32, input length 2k"), "2257.54 2.21 53.25 1.2 193.7 1.13"),
    (dict(method="SERQ-MXFP4", protocol="Batch 32, input length 2k"), "2453.29 2.03 53.34 1.2 202.13 1.08"),
], direction="lower", benchmark="GPU inference", model=names[2], hardware="NVIDIA RTX PRO 6000 Blackwell")

ablations = [dict(model=m) for m in names[2:5]]
table(9, "Table 4", ablations, [
    (dict(protocol="Rank 0"), "9.8 15.09 10.21"),
    (dict(protocol="Rank 16"), "8.28 14.32 9.71"),
    (dict(protocol="Rank 32"), "8.24 14.09 9.59"),
    (dict(protocol="Rank 64"), "8.18 13.97 9.57"),
    (dict(protocol="Rank 128"), "8.07 13.57 9.43"),
    (dict(protocol="Rank 256"), "7.98 13.25 9.32"),
], method="SERQ", **ppl)
table(9, "Table 5", ablations, [
    (dict(calibration="Wiki 512"), "8.07 13.57 9.43"),
    (dict(calibration="Wiki 128"), "7.98 13.6 9.43"),
    (dict(calibration="Wiki 32"), "8.08 13.51 9.45"),
    (dict(calibration="Pile 512"), "7.91 13.63 9.47"),
    (dict(calibration="Pile 128"), "7.96 13.54 9.44"),
    (dict(calibration="Pile 32"), "8.18 13.44 9.52"),
], method="SERQ", **ppl)

generation = [dict(benchmark="GSM8K", shots="5", metric=m) for m in ("flexible extract","strict match")] + [dict(benchmark="LongBench", split=m, metric="score") for m in ("qmsum", "samsum", "repobench-p")]
table(10, "Table 6", generation, [
    (fp, "48.07 47.69 23.43 46.26 66.56"),
    (dict(method="LLM.int4()", activation_bits="8"), "7.88 4.62 13.29 34.2 44.93"),
    (dict(method="L2QER", activation_bits="8"), "36.24 35.33 7.28 25.81 47.03"),
    (dict(method="SERQ", activation_bits="8"), "42.61 42.38 22.97 44.27 63.34"),
    (dict(method="L2QER", activation_bits="4"), "7.96 7.66 0.09 1.98 5.65"),
    (dict(method="SERQ", activation_bits="4"), "23.65 23.12 19.08 40.85 54.78"),
], model=names[2], direction="higher", weight_bits="4")
table(10, "Table 6", generation, [
    (fp, "26.08 25.93 23.94 42.98 64.42"),
    (dict(method="LLM.int4()", activation_bits="8"), "6.76 6.44 15.83 36.42 35.24"),
    (dict(method="L2QER", activation_bits="8"), "18.95 18.42 21.53 40.63 60.18"),
    (dict(method="SERQ", activation_bits="8"), "21.68 21.23 22.25 42.47 60.78"),
    (dict(method="L2QER", activation_bits="4"), "3.56 2.73 14.92 33.87 41.99"),
    (dict(method="SERQ", activation_bits="4"), "16.22 15.77 19.31 42.14 53.67"),
], model=names[4], direction="higher", weight_bits="4")
table(10, "Table 7", [dict(model=names[i]) for i in (0, 3, 4, 5)], [
    (fp, "5.47 9.75 7.81 8.03"),
    (dict(method="only-SAF", activation_bits="8", format="INT (RTN)"), "6.64 25.49 12.75 12.41"),
    (dict(method="SERQ w/o SAF", activation_bits="8", format="INT (RTN)"), "5.64 11.13 8.37 8.56"),
    (dict(method="SERQ", activation_bits="8", format="INT (RTN)"), "5.63 11.1 8.36 8.57"),
    (dict(method="only-SAF", activation_bits="4", format="INT (RTN)"), "7.58 56.92 18.84 20.67"),
    (dict(method="SERQ w/o SAF", activation_bits="4", format="INT (RTN)"), "6.05 13.6 9.36 10.83"),
    (dict(method="SERQ", activation_bits="4", format="INT (RTN)"), "6.03 13.49 9.42 9.57"),
    (dict(method="only-SAF", activation_bits="4", format="MXFP4"), "7.03 17.21 11.49 12.88"),
    (dict(method="SERQ w/o SAF", activation_bits="4", format="MXFP4"), "6.21 13.56 9.59 10.4"),
    (dict(method="SERQ", activation_bits="4", format="MXFP4"), "6.22 13.53 9.69 9.84"),
], weight_bits="4", **ppl)
coverage("Main Tables 1–7 including quality, generation, GPU inference and ablations. Table 6 follows the printed LLaMA-3.2 3B header. Training flags and layer overhead in Table 2, plots and appendix excluded.")
