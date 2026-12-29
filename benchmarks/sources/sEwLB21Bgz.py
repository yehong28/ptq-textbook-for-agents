# DISTRIQUANT: BEYOND RECONSTRUCTION FOR ROBUST BINARY LLMS
cal = "128 C4 sequences, 2048 tokens"
opt = [dict(model="OPT-" + m) for m in ("1.3B", "2.7B", "6.7B")]
llama = [dict(model="LLaMA-" + m) for m in ("2-7B", "2-13B", "3-8B")]
table(7, "Table 1", opt, [
    (dict(method="Full Precision", weight_bits="16", calibration=None), "16.07 14.34 12.71"),
    (dict(method="PB-LLM", weight_bits="1.7"), "168.12 222.15 104.78"),
    (dict(method="BiLLM", weight_bits="1.11"), "64.14 44.77 42.13"),
    (dict(method="OAC", weight_bits="1.11"), "– – –"),
    (dict(method="DBellQuant", weight_bits="1.11"), "42.86 33.19 21.75"),
    (dict(method="ARB-X", weight_bits="1.11"), "47.60 34.97 22.54"),
    (dict(method="ARB-X + DistriQuant", weight_bits="1.11"), "35.39 29.18 20.19"),
    (dict(method="ARB-RC", weight_bits="1.11"), "27.70 21.46 16.97"),
    (dict(method="ARB-RC + DistriQuant", weight_bits="1.11"), "22.99 18.82 15.50"),
], benchmark="C4", metric="perplexity", direction="lower", calibration=cal)
table(7, "Table 1", llama, [
    (dict(method="Full Precision", weight_bits="16", calibration=None), "7.26 6.73 9.45"),
    (dict(method="PB-LLM", weight_bits="1.7"), "80.69 184.67 104.15"),
    (dict(method="BiLLM", weight_bits="1.08"), "39.38 25.87 61.04"),
    (dict(method="OAC", weight_bits="1.08"), "21.64 15.25 –"),
    (dict(method="DBellQuant", weight_bits="1.08"), "21.83 15.14 –"),
    (dict(method="ARB-X", weight_bits="1.08"), "28.02 19.82 41.86"),
    (dict(method="ARB-X + DistriQuant", weight_bits="1.08"), "13.39 11.37 25.24"),
    (dict(method="ARB-RC", weight_bits="1.08"), "20.40 14.77 36.04"),
    (dict(method="ARB-RC + DistriQuant", weight_bits="1.08"), "12.14 10.07 21.22"),
], benchmark="C4", metric="perplexity", direction="lower", calibration=cal)
table(7, "Table 1", opt, [
    (dict(method="Full Precision", weight_bits="16", calibration=None), "14.62 12.47 10.86"),
    (dict(method="PB-LLM", weight_bits="1.7"), "239.81 278.27 144.25"),
    (dict(method="BiLLM", weight_bits="1.11"), "69.05 48.61 47.65"),
    (dict(method="OAC", weight_bits="1.11"), "– – –"),
    (dict(method="DBellQuant", weight_bits="1.11"), "43.42 31.47 18.89"),
    (dict(method="ARB-X", weight_bits="1.11"), "45.40 34.37 20.07"),
    (dict(method="ARB-X + DistriQuant", weight_bits="1.11"), "32.65 26.63 17.53"),
    (dict(method="ARB-RC", weight_bits="1.11"), "26.40 19.84 14.92"),
    (dict(method="ARB-RC + DistriQuant", weight_bits="1.11"), "21.67 16.85 13.38"),
], benchmark="WikiText2", metric="perplexity", direction="lower", calibration=cal)
table(7, "Table 1", llama, [
    (dict(method="Full Precision", weight_bits="16", calibration=None), "5.47 4.88 6.14"),
    (dict(method="PB-LLM", weight_bits="1.7"), "66.41 236.40 73.08"),
    (dict(method="BiLLM", weight_bits="1.08"), "32.31 21.35 55.80"),
    (dict(method="OAC", weight_bits="1.08"), "19.50 13.15 –"),
    (dict(method="DBellQuant", weight_bits="1.08"), "17.91 12.79 –"),
    (dict(method="ARB-X", weight_bits="1.08"), "21.61 14.86 31.98"),
    (dict(method="ARB-X + DistriQuant", weight_bits="1.08"), "10.21 8.42 18.03"),
    (dict(method="ARB-RC", weight_bits="1.08"), "16.25 12.47 27.42"),
    (dict(method="ARB-RC + DistriQuant", weight_bits="1.08"), "9.68 7.67 15.68"),
], benchmark="WikiText2", metric="perplexity", direction="lower", calibration=cal)
table(7, "Table 1", opt, [
    (dict(method="Full Precision", weight_bits="16", calibration=None), "20.29 17.97 15.77"),
    (dict(method="PB-LLM", weight_bits="1.7"), "324.62 183.97 169.49"),
    (dict(method="BiLLM", weight_bits="1.11"), "115.94 88.52 69.41"),
    (dict(method="ARB-X", weight_bits="1.11"), "71.96 54.28 31.23"),
    (dict(method="ARB-X + DistriQuant", weight_bits="1.11"), "54.32 43.66 26.56"),
    (dict(method="ARB-RC", weight_bits="1.11"), "43.03 31.77 22.31"),
    (dict(method="ARB-RC + DistriQuant", weight_bits="1.11"), "34.40 26.22 19.85"),
], benchmark="PTB", metric="perplexity", direction="lower", calibration=cal)
table(7, "Table 1", llama, [
    (dict(method="Full Precision", weight_bits="16", calibration=None), "37.91 50.93 11.18"),
    (dict(method="PB-LLM", weight_bits="1.7"), "657.24 816.31 106.25"),
    (dict(method="BiLLM", weight_bits="1.08"), "5243.01 309.12 87.25"),
    (dict(method="ARB-X", weight_bits="1.08"), "783.66 208.06 62.69"),
    (dict(method="ARB-X + DistriQuant", weight_bits="1.08"), "158.16 99.14 26.47"),
    (dict(method="ARB-RC", weight_bits="1.08"), "763.19 197.70 47.88"),
    (dict(method="ARB-RC + DistriQuant", weight_bits="1.08"), "308.26 138.43 24.45"),
], benchmark="PTB", metric="perplexity", direction="lower", calibration=cal)
table(9, "Table 2", [dict(benchmark=b) for b in "LAMBADA PIQA OBQA WinoGrande ARC-E ARC-C HellaSwag COPA Average".split()], [
    (dict(llama[0], method="ARB-RC"), "51.66 64.85 19.40 59.51 50.97 24.32 36.79 71.00 47.31"),
    (dict(llama[0], method="DBELL"), "41.63 64.85 17.60 56.91 50.38 23.98 35.65 63.00 44.25"),
    (dict(llama[0], method="ARB-RC + DistriQuant"), "66.76 70.78 21.40 60.85 64.94 30.63 44.43 77.00 54.60"),
    (dict(llama[1], method="ARB-RC"), "66.02 69.59 23.20 61.48 61.28 29.18 38.73 81.00 53.81"),
    (dict(llama[1], method="DBELL"), "55.75 68.44 20.80 61.64 60.10 28.16 39.08 78.00 51.50"),
    (dict(llama[1], method="ARB-RC + DistriQuant"), "75.08 74.86 28.40 68.03 69.82 36.35 48.31 88.00 61.11"),
    (dict(llama[2], method="ARB-RC"), "48.85 61.43 20.20 57.46 45.83 22.01 35.39 76.00 45.90"),
    (dict(llama[2], method="DBELL"), "34.78 59.30 17.80 54.85 36.78 18.86 33.40 73.00 41.10"),
    (dict(llama[2], method="ARB-RC + DistriQuant"), "69.32 72.69 25.60 64.80 66.04 31.48 44.64 82.00 57.07"),
], metric="accuracy", shots="0", direction="higher", unit="%", weight_bits="1.08", calibration=cal)
table(9, "Table 3", [dict(benchmark=b, metric="perplexity", direction="lower") for b in ("C4","WikiText2","PTB")] + [dict(benchmark=b, metric="accuracy", direction="higher") for b in ("AveQA","GSM8K","MMLU")], [
    (dict(model="Qwen2-7B", method="ARB-RC"), "22.63 16.99 28.33 53.95 7.43 40.96"),
    (dict(model="Qwen2-7B", method="DBellQuant"), "29.03 28.52 47.27 47.01 2.35 26.27"),
    (dict(model="Qwen2-7B", method="ARB-RC + DistriQuant"), "18.15 13.51 22.86 56.89 17.66 46.47"),
    (dict(model="Qwen2.5-7B", method="ARB-RC"), "24.32 17.08 29.47 54.79 11.45 43.36"),
    (dict(model="Qwen2.5-7B", method="DBellQuant"), "29.52 25.10 43.99 49.02 2.58 29.26"),
    (dict(model="Qwen2.5-7B", method="ARB-RC + DistriQuant"), "19.65 14.12 25.98 57.14 21.53 45.90"),
    (dict(model="Qwen3-8B", method="ARB-RC"), "32.71 26.03 44.56 53.56 14.18 49.68"),
    (dict(model="Qwen3-8B", method="DBellQuant"), "50.88 58.16 86.66 43.84 1.44 39.18"),
    (dict(model="Qwen3-8B", method="ARB-RC + DistriQuant"), "24.38 22.67 30.22 58.53 39.65 55.85"),
], calibration=cal)
coverage("Main Tables 1–3. Raw scores retained. Parenthetical gains, figures and appendix excluded.")
