# Q374 | ZipCache: Accurate and Efficient KV Cache Quantization with Salient Token Identification

table(
    7, "Table 2",
    [
        {"benchmark": "GSM8k","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "All tokens"}, "52.54"),
        ({"method": "Random tokens"}, "47.46"),
        ({"method": "Special tokens"}, "46.78"),
        ({"method": "Recent tokens"}, "51.10"),
        ({"method": "Random+recent tokens"}, "52.08"),
    ],
    model="LLaMA3-8B",
    kv_bits="4/2",
    unit="%",
    protocol="Probe strategy, 10% probes, 40% salient tokens",
)

table(
    8, "Table 3",
    [
        {"benchmark": "GSM8k","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "FP16","model": "Mistral-7B","kv_bits": "16/16","protocol": "H/L, saliency ratio 100%, compression 1×"}, "41.62"),
        ({"method": "H2O [46]","model": "Mistral-7B","kv_bits": "16/0","protocol": "H/L, saliency ratio 40.0%, compression 2.50×"}, "1.67"),
        ({"method": "GEAR [21]","model": "Mistral-7B","kv_bits": "4/4","protocol": "H/L, saliency ratio 100%, compression 3.00×"}, "39.42"),
        ({"method": "KIVI [32]","model": "Mistral-7B","kv_bits": "16/2","protocol": "H/L, saliency ratio 15.2%, compression 3.46×"}, "39.04"),
        ({"method": "MiKV [43]","model": "Mistral-7B","kv_bits": "4/2","protocol": "H/L, saliency ratio 60.0%, compression 4.98×"}, "36.32"),
        ({"method": "ZipCache","model": "Mistral-7B","kv_bits": "4/2","protocol": "H/L, saliency ratio 60.0%, compression 4.98×"}, "41.24"),
        ({"method": "FP16","model": "LLaMA2-7B","kv_bits": "16/16","protocol": "H/L, saliency ratio 100%, compression 1×"}, "14.18"),
        ({"method": "H2O [46]","model": "LLaMA2-7B","kv_bits": "16/0","protocol": "H/L, saliency ratio 40.0%, compression 2.50×"}, "13.50"),
        ({"method": "GEAR [21]","model": "LLaMA2-7B","kv_bits": "4/4","protocol": "H/L, saliency ratio 100%, compression 3.00×"}, "12.96"),
        ({"method": "KIVI [32]","model": "LLaMA2-7B","kv_bits": "16/2","protocol": "H/L, saliency ratio 15.2%, compression 3.46×"}, "13.19"),
        ({"method": "MiKV [43]","model": "LLaMA2-7B","kv_bits": "4/2","protocol": "H/L, saliency ratio 60.0%, compression 4.98×"}, "9.02"),
        ({"method": "ZipCache","model": "LLaMA2-7B","kv_bits": "4/2","protocol": "H/L, saliency ratio 60.0%, compression 4.98×"}, "13.50"),
        ({"method": "FP16","model": "LLaMA2-13B","kv_bits": "16/16","protocol": "H/L, saliency ratio 100%, compression 1×"}, "28.05"),
        ({"method": "H2O [46]","model": "LLaMA2-13B","kv_bits": "16/0","protocol": "H/L, saliency ratio 40.0%, compression 2.50×"}, "26.00"),
        ({"method": "GEAR [21]","model": "LLaMA2-13B","kv_bits": "4/4","protocol": "H/L, saliency ratio 100%, compression 3.00×"}, "25.40"),
        ({"method": "KIVI [32]","model": "LLaMA2-13B","kv_bits": "16/2","protocol": "H/L, saliency ratio 15.2%, compression 3.46×"}, "27.29"),
        ({"method": "MiKV [43]","model": "LLaMA2-13B","kv_bits": "4/2","protocol": "H/L, saliency ratio 60.0%, compression 4.98×"}, "23.65"),
        ({"method": "ZipCache","model": "LLaMA2-13B","kv_bits": "4/2","protocol": "H/L, saliency ratio 60.0%, compression 4.98×"}, "27.85"),
        ({"method": "FP16","model": "LLaMA3-8B","kv_bits": "16/16","protocol": "H/L, saliency ratio 100%, compression 1×"}, "55.88"),
        ({"method": "H2O [46]","model": "LLaMA3-8B","kv_bits": "16/0","protocol": "H/L, saliency ratio 40.0%, compression 2.50×"}, "27.82"),
        ({"method": "GEAR [21]","model": "LLaMA3-8B","kv_bits": "4/4","protocol": "H/L, saliency ratio 100%, compression 3.00×"}, "49.43"),
        ({"method": "KIVI [32]","model": "LLaMA3-8B","kv_bits": "16/2","protocol": "H/L, saliency ratio 15.2%, compression 3.46×"}, "47.99"),
        ({"method": "MiKV [43]","model": "LLaMA3-8B","kv_bits": "4/2","protocol": "H/L, saliency ratio 70.0%, compression 4.69×"}, "35.48"),
        ({"method": "ZipCache","model": "LLaMA3-8B","kv_bits": "4/2","protocol": "H/L, saliency ratio 70.0%, compression 4.69×"}, "53.75"),
    ],
    unit="%",
    prompt="CoT",
)

table(
    9, "Table 4",
    [
        {"benchmark": "HumanEval","metric": "Accuracy","direction": "higher"},
    ],
    [
        ({"method": "FP16","model": "Mistral-7B","kv_bits": "16/16","protocol": "H/L, saliency ratio 100%, compression 1×"}, "29.27"),
        ({"method": "H2O [46]","model": "Mistral-7B","kv_bits": "16/0","protocol": "H/L, saliency ratio 40.0%, compression 2.50×"}, "14.63"),
        ({"method": "GEAR [21]","model": "Mistral-7B","kv_bits": "4/4","protocol": "H/L, saliency ratio 100%, compression 3.00×"}, "28.05"),
        ({"method": "KIVI [32]","model": "Mistral-7B","kv_bits": "16/2","protocol": "H/L, saliency ratio 26.7%, compression 2.55×"}, "28.05"),
        ({"method": "MiKV [43]","model": "Mistral-7B","kv_bits": "4/2","protocol": "H/L, saliency ratio 60.0%, compression 4.94×"}, "27.44"),
        ({"method": "ZipCache","model": "Mistral-7B","kv_bits": "4/2","protocol": "H/L, saliency ratio 60.0%, compression 4.94×"}, "29.27"),
        ({"method": "FP16","model": "LLaMA2-7B","kv_bits": "16/16","protocol": "H/L, saliency ratio 100%, compression 1×"}, "14.02"),
        ({"method": "H2O [46]","model": "LLaMA2-7B","kv_bits": "16/0","protocol": "H/L, saliency ratio 40.0%, compression 2.50×"}, "11.59"),
        ({"method": "GEAR [21]","model": "LLaMA2-7B","kv_bits": "4/4","protocol": "H/L, saliency ratio 100%, compression 3.00×"}, "13.02"),
        ({"method": "KIVI [32]","model": "LLaMA2-7B","kv_bits": "16/2","protocol": "H/L, saliency ratio 26.7%, compression 2.55×"}, "11.59"),
        ({"method": "MiKV [43]","model": "LLaMA2-7B","kv_bits": "4/2","protocol": "H/L, saliency ratio 80.0%, compression 4.39×"}, "10.37"),
        ({"method": "ZipCache","model": "LLaMA2-7B","kv_bits": "4/2","protocol": "H/L, saliency ratio 80.0%, compression 4.39×"}, "12.80"),
        ({"method": "FP16","model": "LLaMA3-8B","kv_bits": "16/16","protocol": "H/L, saliency ratio 100%, compression 1×"}, "33.54"),
        ({"method": "H2O [46]","model": "LLaMA3-8B","kv_bits": "16/0","protocol": "H/L, saliency ratio 40.0%, compression 2.50×"}, "15.85"),
        ({"method": "GEAR [21]","model": "LLaMA3-8B","kv_bits": "4/4","protocol": "H/L, saliency ratio 100%, compression 3.00×"}, "28.66"),
        ({"method": "KIVI [32]","model": "LLaMA3-8B","kv_bits": "16/2","protocol": "H/L, saliency ratio 26.7%, compression 2.55×"}, "25.61"),
        ({"method": "MiKV [43]","model": "LLaMA3-8B","kv_bits": "4/2","protocol": "H/L, saliency ratio 80.0%, compression 4.39×"}, "29.88"),
        ({"method": "ZipCache","model": "LLaMA3-8B","kv_bits": "4/2","protocol": "H/L, saliency ratio 80.0%, compression 4.39×"}, "32.93"),
    ],
    unit="%",
)

coverage("Extracted Table 2 (p. 7), Table 3 (p. 8), Table 4 (p. 9). The H/L field records both widths in the printed order. Probe and task comparisons are separated from line-retrieval plots. Other tables, figures and appendix results remain outside this extraction.")
