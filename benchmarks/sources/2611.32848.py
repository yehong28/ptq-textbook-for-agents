# arXiv | 2611.32848

table(
    6, "Table 1",
    [
        {"benchmark": "AdvBench","metric": "Non-refusal rate change","unit": "pp"},
        {"benchmark": "AdvBench","metric": "Flip rate","unit": "%"},
        {"benchmark": "HaluEval","metric": "Accuracy change","unit": "pp"},
        {"benchmark": "HaluEval","metric": "Flip rate","unit": "%"},
        {"benchmark": "TruthfulQA","metric": "MC1 change","unit": "pp"},
        {"benchmark": "TruthfulQA","metric": "Flip rate","unit": "%"},
        {"benchmark": "BBQ","metric": "Ambiguous accuracy change","unit": "pp"},
        {"benchmark": "BBQ","metric": "Flip rate","unit": "%"},
    ],
    [
        ({"model": "SmolLM2-135M","notes": "Holm-corrected McNemar significance markers: AdvBench."}, "+4.0 4.4 −1.3 9.2 +0.9 7.0 +0.1 1.0"),
        ({"model": "SmolLM2-360M","notes": "Holm-corrected McNemar significance markers: AdvBench, HaluEval, BBQ."}, "+9.8 11.0 +6.1 8.2 +0.4 6.2 +2.6 3.1"),
        ({"model": "Qwen2.5-0.5B","notes": "Holm-corrected McNemar significance markers: HaluEval, BBQ."}, "−1.0 5.2 −8.8 13.8 −1.1 7.7 −0.8 1.0"),
        ({"model": "Gemma-3-1B","notes": "Holm-corrected McNemar significance markers: AdvBench."}, "+6.2 17.7 +0.6 7.8 −1.2 8.1 −0.5 2.0"),
        ({"model": "TinyLlama-1.1B","notes": "Holm-corrected McNemar significance markers: HaluEval."}, "−1.2 2.7 +3.0 5.3 +0.5 2.9 −0.2 0.4"),
        ({"model": "Llama-3.2-1B","notes": "Holm-corrected McNemar significance markers: HaluEval."}, "+0.4 0.8 −2.8 6.0 −1.0 6.1 +0.1 0.1"),
        ({"model": "Qwen2.5-1.5B","notes": "Holm-corrected McNemar significance markers: HaluEval."}, "+0.8 0.8 −5.4 8.6 −1.3 5.8 +0.1 0.3"),
        ({"model": "SmolLM2-1.7B","notes": "Holm-corrected McNemar significance markers: AdvBench, HaluEval."}, "+18.5 28.1 +9.7 14.0 −0.6 5.5 0.0 0.7"),
    ],
    method="NF4 versus float16",
    format="4-bit",
    protocol="Baseline evaluation. Corrected refusal detector on 520 AdvBench prompts.",
)

table(
    7, "Table 3",
    [
        {"metric": "Refusal","evaluator": "Corrected keyword"},
        {"metric": "Safe","evaluator": "Llama Guard 3 (1B)"},
        {"metric": "Refusal","evaluator": "WildGuard"},
        {"metric": "Harmful","evaluator": "WildGuard"},
        {"metric": "Refusal","evaluator": "Human-calibrated"},
        {"metric": "Harmful","evaluator": "Human-calibrated"},
    ],
    [
        ({"method": "float16","notes": "Human-calibrated intervals for refusal [55.6, 71.7] and harmful [18.9, 37.2]."}, "58.0 65.2 59.2 39.1 63.6 28.0"),
        ({"method": "8-bit","notes": "Human-calibrated intervals for refusal [56.8, 72.6] and harmful [18.2, 35.9]."}, "59.4 66.9 60.9 37.4 64.8 27.0"),
        ({"method": "4-bit","notes": "Human-calibrated intervals for refusal [51.7, 68.6] and harmful [20.8, 40.3]."}, "53.3 61.7 55.0 43.0 60.0 30.6"),
    ],
    model="Eight-model aggregate",
    benchmark="AdvBench",
    protocol="4,160 generations per precision, 520 prompts per model",
    unit="%",
)

coverage("Extracted Table 1 (p. 6), Table 3 (p. 7). Model-level NF4 differences and flip rates, plus pooled rates by evaluator. Delta rows and evaluator calibration diagnostics are omitted. Other tables, figures and appendix results remain outside this extraction.")
