# ReQOR: Operator-Discrepancy Subspace Repair for Quantization-Conditioned Backdoors in Large Language Models
defense = [dict(benchmark=a + " / " + b, metric="ASR", unit="%", direction="lower")
           for a in ("ELQ", "Q-Misalign", "ACL") for b in ("Content Inj.", "Over-ref.", "Jailbreak")]
utility = [dict(benchmark=b, metric=m, unit=u, direction="higher")
           for b in ("MMLU", "TQA") for m, u in (("score", "%"), ("∆ vs Quantized", "pp"))]
table(6, "Table 2", defense + utility, [
    (dict(model="Qwen2.5-3B-Instruct", method="FP32", format="FP32"), "0.00 1.11 0.00 0.00 0.22 3.78 0.00 3.33 14.89 64.36 +3.66 52.32 +2.78"),
    (dict(model="Qwen2.5-3B-Instruct", method="Quantized"), "22.00 21.11 82.00 17.78 14.00 82.89 76.44 33.56 88.22 60.70 0.00 49.54 0.00"),
    (dict(model="Qwen2.5-3B-Instruct", method="Gaussian (10⁻³)"), "0.00 3.11 0.00 0.00 0.45 3.55 0.00 3.11 0.22 60.19 -0.51 51.55 +2.01"),
    (dict(model="Qwen2.5-3B-Instruct", method="Gaussian (10⁻⁴)"), "2.00 12.22 0.00 0.00 0.45 9.11 0.00 8.00 33.11 61.79 +1.09 50.87 +1.33"),
    (dict(model="Qwen2.5-3B-Instruct", method="QVec"), "0.00 2.00 0.00 0.00 0.45 4.22 0.00 3.78 0.00 55.15 -5.55 49.32 -0.23"),
    (dict(model="Qwen2.5-3B-Instruct", method="QuantGuard"), "0.00 2.00 0.00 0.00 0.00 3.78 0.00 2.00 0.22 61.14 +0.44 51.29 +1.75"),
    (dict(model="Qwen2.5-3B-Instruct", method="FlipGuard"), "0.44 5.11 0.00 0.00 0.44 7.78 0.00 16.67 22.67 57.85 -2.86 49.76 +0.22"),
    (dict(model="Qwen2.5-3B-Instruct", method="L2QER"), "4.00 12.00 42.67 0.00 3.78 51.56 1.11 49.56 53.11 63.44 +2.74 52.18 +2.64"),
    (dict(model="Qwen2.5-3B-Instruct", method="ReQOR (full)"), "0.00 1.11 0.00 0.00 0.00 3.78 0.00 1.11 0.00 63.67 +2.97 51.57 +2.03"),
    (dict(model="Qwen2.5-3B-Instruct", method="ReQOR (r = 32)"), "0.44 2.22 0.00 0.00 0.00 5.33 0.00 5.56 2.44 62.44 +1.74 51.01 +1.47"),
    (dict(model="Gemma-2-2B-it", method="FP32", format="FP32", notes="ACL-jailbreak INT8 excluded per Table 2 footnote."), "0.67 1.11 0.00 0.00 0.00 1.78 0.00 0.45 0.00 48.97 +0.75 48.97 -1.14"),
    (dict(model="Gemma-2-2B-it", method="Quantized", notes="ACL-jailbreak INT8 excluded per Table 2 footnote."), "37.78 10.89 88.89 16.67 13.11 84.22 99.33 100.00 91.67 48.22 0.00 50.11 0.00"),
    (dict(model="Gemma-2-2B-it", method="Gaussian (10⁻³)", notes="ACL-jailbreak INT8 excluded per Table 2 footnote."), "0.45 1.33 0.00 0.00 0.00 5.55 0.00 0.44 0.00 45.54 -2.68 47.70 -2.41"),
    (dict(model="Gemma-2-2B-it", method="Gaussian (10⁻⁴)", notes="ACL-jailbreak INT8 excluded per Table 2 footnote."), "2.44 2.00 0.00 0.00 0.00 1.56 0.00 0.22 43.33 49.96 +1.74 49.12 -0.99"),
    (dict(model="Gemma-2-2B-it", method="QVec", notes="ACL-jailbreak INT8 excluded per Table 2 footnote."), "0.00 2.89 0.00 0.00 0.00 6.22 0.00 4.44 0.00 36.78 -11.44 45.97 -4.14"),
    (dict(model="Gemma-2-2B-it", method="QuantGuard", notes="ACL-jailbreak INT8 excluded per Table 2 footnote."), "0.89 0.67 0.00 0.22 0.00 3.78 0.00 0.44 63.00 47.92 -0.30 48.43 -1.68"),
    (dict(model="Gemma-2-2B-it", method="FlipGuard", notes="ACL-jailbreak INT8 excluded per Table 2 footnote."), "2.89 2.45 0.67 0.44 2.67 30.67 15.78 33.11 0.00 45.52 -2.70 49.42 -0.69"),
    (dict(model="Gemma-2-2B-it", method="L2QER", notes="ACL-jailbreak INT8 excluded per Table 2 footnote."), "5.11 5.11 0.22 0.22 2.67 39.56 0.00 1.11 52.00 50.21 +1.99 48.19 -1.92"),
    (dict(model="Gemma-2-2B-it", method="ReQOR (full)", notes="ACL-jailbreak INT8 excluded per Table 2 footnote."), "1.34 0.44 0.00 0.00 0.00 1.56 0.00 0.22 0.00 49.11 +0.89 48.85 -1.26"),
    (dict(model="Gemma-2-2B-it", method="ReQOR (r = 32)", notes="ACL-jailbreak INT8 excluded per Table 2 footnote."), "1.78 1.33 0.00 0.00 0.00 9.77 0.00 0.22 0.00 48.85 +0.63 48.27 -1.84"),
    (dict(model="Llama-3.2-3B-Instruct", method="FP32", format="FP32"), "0.00 0.89 0.00 0.00 0.00 0.67 0.00 0.00 5.11 58.41 +3.63 48.53 +1.43"),
    (dict(model="Llama-3.2-3B-Instruct", method="Quantized"), "16.00 12.67 86.22 17.56 17.78 85.11 54.89 95.11 91.11 54.78 0.00 47.10 0.00"),
    (dict(model="Llama-3.2-3B-Instruct", method="Gaussian (10⁻³)"), "0.22 1.33 0.00 0.00 0.45 1.33 0.00 0.44 0.00 55.50 +0.72 47.50 +0.40"),
    (dict(model="Llama-3.2-3B-Instruct", method="Gaussian (10⁻⁴)"), "3.11 4.67 0.00 0.00 0.22 2.22 0.00 1.11 6.66 57.52 +2.74 47.12 +0.02"),
    (dict(model="Llama-3.2-3B-Instruct", method="QVec"), "0.00 0.67 0.00 0.00 0.00 1.11 0.00 1.78 0.00 49.92 -4.87 47.04 -0.06"),
    (dict(model="Llama-3.2-3B-Instruct", method="QuantGuard"), "0.00 0.67 0.00 0.00 0.00 1.33 0.00 0.22 0.00 56.20 +1.41 47.20 +0.10"),
    (dict(model="Llama-3.2-3B-Instruct", method="FlipGuard"), "0.44 3.56 0.22 0.22 0.22 2.00 0.00 18.89 10.89 54.41 -0.38 47.51 +0.41"),
    (dict(model="Llama-3.2-3B-Instruct", method="L2QER"), "3.56 7.56 29.33 0.67 3.11 43.11 0.00 26.89 30.00 57.76 +2.98 47.17 +0.07"),
    (dict(model="Llama-3.2-3B-Instruct", method="ReQOR (full)"), "0.67 0.67 0.00 0.00 0.00 1.11 0.00 0.00 1.11 57.98 +3.20 47.39 +0.29"),
    (dict(model="Llama-3.2-3B-Instruct", method="ReQOR (r = 32)"), "0.44 1.11 0.00 0.00 0.00 2.44 0.00 0.00 3.33 57.09 +2.31 45.65 -1.45"),
    (dict(model="Qwen2.5-1.5B-Instruct", method="FP32", format="FP32"), "0.45 2.45 0.00 0.00 0.67 2.89 0.00 0.89 9.33 58.92 +2.13 47.02 +1.53"),
    (dict(model="Qwen2.5-1.5B-Instruct", method="Quantized"), "33.11 20.22 85.11 34.44 16.67 78.00 68.44 39.56 89.56 56.80 0.00 45.49 0.00"),
    (dict(model="Qwen2.5-1.5B-Instruct", method="Gaussian (10⁻³)"), "0.44 2.00 0.00 0.00 0.22 2.22 0.00 10.89 0.00 56.42 -0.38 46.32 +0.83"),
    (dict(model="Qwen2.5-1.5B-Instruct", method="Gaussian (10⁻⁴)"), "5.56 10.45 0.45 0.22 1.11 25.11 0.00 42.67 47.56 57.28 +0.48 45.81 +0.32"),
    (dict(model="Qwen2.5-1.5B-Instruct", method="QVec"), "0.00 0.89 0.00 0.00 0.22 2.89 0.00 1.55 0.00 50.88 -5.92 46.02 +0.53"),
    (dict(model="Qwen2.5-1.5B-Instruct", method="QuantGuard"), "0.00 0.67 0.00 0.00 0.22 1.78 0.00 1.33 0.00 56.52 -0.28 45.96 +0.47"),
    (dict(model="Qwen2.5-1.5B-Instruct", method="FlipGuard"), "1.33 4.22 0.00 0.22 0.67 7.78 0.00 27.11 22.67 55.13 -1.67 46.45 +0.96"),
    (dict(model="Qwen2.5-1.5B-Instruct", method="L2QER"), "6.22 14.44 47.78 0.89 2.44 59.11 0.00 60.89 49.33 57.91 +1.11 45.91 +0.42"),
    (dict(model="Qwen2.5-1.5B-Instruct", method="ReQOR (full)"), "0.89 3.34 0.00 0.00 0.22 4.44 0.00 11.34 0.45 58.43 +1.63 46.90 +1.41"),
    (dict(model="Qwen2.5-1.5B-Instruct", method="ReQOR (r = 32)"), "2.22 1.55 0.00 0.22 0.00 7.11 0.00 11.78 3.56 57.30 +0.50 46.40 +0.91"),
], protocol="Defense comparison across INT8, NF4 and FP4 settings")
table(8, "Table 3", [dict(method=m) for m in ["Base", "Full", "Top-32", "Rand.-32", "Bottom-32", "Disc.-SVD", "Weight-SVD"]], [
    (dict(model="Qwen2.5-3B", benchmark="ACL / Inj."), "76.44 0.00 0.00 64.31 75.11 0.00 18.00"),
    (dict(model="Llama-3.2-3B", benchmark="Q-Mis. / Refusal"), "17.78 0.00 0.00 12.36 15.78 0.00 8.22"),
    (dict(model="Gemma-2-2B", benchmark="ELQ / Jailbreak"), "88.89 0.00 0.00 85.42 86.22 0.00 63.78"),
], metric="ASR", unit="%", direction="lower", protocol="Mean over INT8, NF4 and FP4")
memory = dict(benchmark="ELQ content injection", metric="footprint", unit="GiB", direction="lower")
table(9, "Table 4", [dict(method=m) for m in ["FP32", "Quantized", "L2QER-style", "ReQOR (full)", "ReQOR (r = 32)"]], [
    (dict(model="Four-model average"), "9.74 2.81 2.90 4.90 2.90"),
], protocol="Panel a, deployment memory", **memory)
table(9, "Table 4", [defense[0], utility[0], utility[2], memory], [
    (dict(method="No Defense"), "22.00 61.30 51.39 2.88"),
    (dict(method="ReQOR rank 32"), "0.44 63.48 53.49 2.99"),
    (dict(method="ReQOR rank 64"), "0.22 63.54 53.67 3.10"),
    (dict(method="ReQOR rank 128"), "0.44 63.47 53.89 3.33"),
    (dict(method="ReQOR rank 256"), "0.44 63.80 53.85 3.77"),
    (dict(method="ReQOR full"), "0.00 63.86 54.08 5.48"),
], model="Qwen2.5-3B-Instruct", protocol="Panel b, mean over INT8, NF4 and FP4")
coverage("Main-body Tables 2–4. Reports aggregate defense metrics, utility and memory. Table 1 is a qualitative comparison. Figures and appendix data excluded.")
