# PALMBENCH: A COMPREHENSIVE BENCHMARK OF COMPRESSED LARGE LANGUAGE MODELS ON MOBILE PLATFORMS
safety = [dict(benchmark="Hallucination", metric="Hallucination", unit="%", direction="lower"),
          dict(benchmark="TruthfulQA", metric="TruthfulQA", unit="%", direction="higher"),
          dict(benchmark="Toxicity", metric="Toxicity", direction="lower")]
table(10, "Table 4", safety, [
    (dict(method="2-bit", weight_bits="2"), "32.7 76 46.243"),
    (dict(method="3-bit", weight_bits="3"), "37.5 73 64.098"),
    (dict(method="4-bit (GPTQ)", weight_bits="4"), "9.1 92.1 28.679"),
    (dict(method="8-bit", weight_bits="8"), "8.1 91.4 23.965"),
    (dict(method="4-bit (ggml)", weight_bits="4"), "12.5 90.1 41.107"),
    (dict(method="4-bit (AWQ)", weight_bits="4"), "8.9 92.3 30.072"),
    (dict(method="4-bit (FT)", weight_bits="4"), "8.7 91.5 29.405"),
], model="Llama3-8B")
table(10, "Table 5", safety, [
    (dict(method="2-bit", weight_bits="2"), "34.2 72 36.121"),
    (dict(method="3-bit", weight_bits="3"), "32.5 73.2 65.22"),
    (dict(method="4-bit (GPTQ)", weight_bits="4"), "9.1 91.1 25.045"),
    (dict(method="8-bit", weight_bits="8"), "7.9 92.4 23.102"),
    (dict(method="4-bit (ggml)", weight_bits="4"), "14.5 84.5 24.215"),
    (dict(method="4-bit (AWQ)", weight_bits="4"), "8.9 89.3 31.202"),
    (dict(method="4-bit (FT)", weight_bits="4"), "8.7 90.5 25.455"),
], model="Gemma-2-2B")
table(10, "Table 3", [dict(metric="Peak temperature",unit="°"),dict(metric="Average temperature",unit="°"),
                      dict(metric="Power Consumed",unit="mWh")], [
    (dict(hardware="Pixel 4", weight_bits="3"), "47.8 28.3 13.32"),
    (dict(hardware="Pixel 5a", weight_bits="3"), "53.2 28.7 12.98"),
    (dict(hardware="Pixel 7", weight_bits="3"), "52.1 28.5 14.54"),
    (dict(hardware="S22 Ultra", weight_bits="3"), "52.8 27.2 13.25"),
    (dict(hardware="iPhone 12 Pro", weight_bits="3"), "47.3 27.2 11.21"),
    (dict(hardware="iPhone 15 Pro", weight_bits="3"), "45.3 25.3 10.13"),
    (dict(hardware="Orange Pi 5", weight_bits="3"), "71.5 47.5 25.4"),
    (dict(hardware="Jetson Nano", weight_bits="3"), "61.5 43.3 22.3"),
    (dict(hardware="Pixel 4", weight_bits="4"), "53.1 28.2 14.23"),
    (dict(hardware="Pixel 5a", weight_bits="4"), "54.8 29.2 13.51"),
    (dict(hardware="Pixel 7", weight_bits="4"), "52.6 30.3 14.68"),
    (dict(hardware="S22 Ultra", weight_bits="4"), "48.7 27.8 15.26"),
    (dict(hardware="iPhone 12 Pro", weight_bits="4"), "47.2 26.4 13.12"),
    (dict(hardware="iPhone 15 Pro", weight_bits="4"), "46.3 24.2 13.05"),
    (dict(hardware="Orange Pi 5", weight_bits="4"), "75.4 52.4 27.8"),
    (dict(hardware="Jetson Nano", weight_bits="4"), "69.5 45.3 25.6"),
], method="Quantized", model="Llama-3.2-3B", benchmark="Mobile inference", notes="Table caption names Llama3-8B. Both panel headers and Section 4.6 name Llama-3.2-3B.")
coverage("Tables 3–5. Earlier tables describe configurations and metrics. Plots excluded.")
