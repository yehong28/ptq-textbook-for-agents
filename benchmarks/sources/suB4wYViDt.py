# STaMP: Sequence Transformation and Mixed Precision for Low-Precision Activation Quantization
models = ["Llama 3 8B","Llama 3.2 1B it","Llama 3.2 3B it","Qwen 2.5 3B it"]
table(9, "Table 2", [dict(model=m) for m in models], [
    (dict(method="FP", weight_bits=None, activation_bits=None, kv_bits=None, mixed_precision=None), "6.14 13.16 11.27 8.56"),
    (dict(method="RTN"), "668 1795 483 99723"),
    (dict(method="SmoothQuant"), "531 883 177 66929"),
    (dict(method="QuaRot"), "9.05 25.78 18.43 94.86"),
    (dict(method="FlatQuant"), "6.89 15.72 12.71 9.29"),
    (dict(method="RTN + STaMP"), "95.3 700 159 18767"),
    (dict(method="SmoothQuant + STaMP"), "93.8 407 88.5 29063"),
    (dict(method="QuaRot + STaMP"), "8.66 23.72 17.57 71.13"),
    (dict(method="FlatQuant + STaMP"), "6.77 15.16 12.40 9.19"),
], benchmark="WikiText-2", metric="perplexity", direction="lower", protocol="Sequence length 2048", weight_bits="4", activation_bits="4", kv_bits="4", mixed_precision="64 8-bit activation and KV tokens for every quantized method, effective A4.125 KV4.125")
coverage("Main Table 2 with all LLM baselines. Image quality and latency tables have interleaved headers and values in the text extraction, so Tables 1 and 3, figures and appendix are excluded.")
