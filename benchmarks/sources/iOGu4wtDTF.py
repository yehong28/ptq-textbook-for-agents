# UniQL: Unified Quantization and Low-rank Compression for Adaptive Edge LLMs
models = [dict(model=m) for m in ("Llama-2-7B", "Llama-3.1-8B", "Qwen-2.5-7B", "Bamba-9B-v2", "Nemotron-H-8B", "Mamba2-8B")]
pair = models[1:3]
accuracy = dict(benchmark="WinoGrande, PIQA, ARC-easy, HellaSwag, ARC-challenge", metric="average accuracy", direction="higher", unit="%", shots="0", evaluator="LM-EVAL", notes="Batch size 16. Length normalization for HellaSwag and ARC-challenge.")
fp = dict(method="FP16", weight_bits="16", format="FP16", protocol="0% pruning")

table(7, "Table 2", models, [
    (fp, "68.8 74.0 72.4 74.6 76.0 70.6"),
    (dict(method="MoDeGPT", protocol="15% pruning", training="No FT"), "66.2 72.4 52.1 - - -"),
    (dict(method="SVD-LLM", protocol="15% pruning", training="No FT"), "56.3 56.7 62.6 - - -"),
    (dict(method="UniQL", protocol="15% pruning", training="No FT"), "66.7 70.5 69.1 70.9 68.9 65.6"),
    (dict(method="SVD-LLM", protocol="15% pruning", training="FT"), "64.7 64.5 69.5 - - -"),
    (dict(method="UniQL", protocol="15% pruning", training="FT"), "67.2 71.9 70.0 72.9 73.0 66.4"),
    (dict(method="MoDeGPT", protocol="25% pruning", training="No FT"), "63.4 64.9 40.8 - - -"),
    (dict(method="SVD-LLM", protocol="25% pruning", training="No FT"), "50.8 45.8 53.2 - - -"),
    (dict(method="UniQL", protocol="25% pruning", training="No FT"), "63.7 67.0 62.1 66.4 60.6 59.8"),
    (dict(method="SVD-LLM", protocol="25% pruning", training="FT"), "62.4 59.5 66.8 - - -"),
    (dict(method="UniQL", protocol="25% pruning", training="FT"), "64.9 69.6 65.8 69.7 67.3 62.7"),
], weight_bits="16", format="FP16", **accuracy)

table(7, "Table 3", models, [
    (fp, "68.8 74.0 72.4 74.6 76.0 70.6"),
    (dict(method="TRT-AWQ", mixed_precision="FP16 embedding and output layers"), "68.1 71.9 70.3 - - -"),
    (dict(method="TAO-HQQ", mixed_precision="FP16 embedding and output layers"), "68.4 72.4 72.1 - - -"),
    (dict(method="UniQL", mixed_precision="FP16 embedding and output layers"), "68.2 72.9 72.0 74.8 74.9 69.3"),
    (dict(method="GPTQ", mixed_precision="4-bit embedding and output layers"), "67.9 71.3 70.0 73.6 74.9 68.1"),
    (dict(method="UniQL", mixed_precision="4-bit embedding and output layers"), "67.8 72.3 71.0 73.8 74.8 69.3"),
], weight_bits="4", protocol="0% pruning", training="No FT", **accuracy)

table(8, "Table 4", models, [
    (fp, "68.8 74.0 72.4 74.6 76.0 70.6"),
    (dict(method="MoDeGPT + GPTQ", protocol="15% pruning, 4.7× reduction", training="FT", weight_bits="4"), "63.7 64.2 52.2 - - -"),
    (dict(method="MoDeGPT + GPTQ", protocol="25% pruning, 4.7× reduction", training="FT", weight_bits="4"), "60.3 59.3 48.4 - - -"),
    (dict(method="SVD-LLM", protocol="15% pruning, 4.7× reduction", mixed_precision="FP16 embedding and output layers", training="FT", weight_bits="4"), "63.2 60.6 66.8 - - -"),
    (dict(method="SVD-LLM", protocol="25% pruning, 4.7× reduction", mixed_precision="FP16 embedding and output layers", training="FT", weight_bits="4"), "59.1 54.2 64.6 - - -"),
    (dict(method="UniQL", protocol="0% pruning, 4× reduction", training="FT", weight_bits="4"), "67.6 73.6 72.4 75.1 73.3 69.3"),
    (dict(method="UniQL", protocol="15% pruning, 4.7× reduction", training="FT", weight_bits="4"), "65.6 71.4 68.1 70.3 70.5 65.8"),
    (dict(method="UniQL", protocol="25% pruning, 5.3× reduction", training="FT", weight_bits="4"), "63.5 67.7 64.0 67.4 64.7 61.8"),
    (dict(method="UniQL", protocol="35% pruning, 6.1× reduction", training="FT", weight_bits="4"), "61.0 62.7 58.1 62.7 59.0 57.7"),
], **accuracy)

awq = dict(method="TRT-AWQ", weight_bits="4", activation_bits="16", mixed_precision="FP16 embedding and output layers", protocol="0% pruning")
hqq = dict(awq, method="TAO-HQQ")
u0 = dict(method="UniQL", weight_bits="4", protocol="0% pruning")
u35 = dict(u0, protocol="35% pruning")
table(9, "Table 6", pair + [models[4]], [
    (fp, "16.0 15.2 16.2"),
    (dict(method="MoDeGPT", weight_bits="16", protocol="15% pruning"), "13.9 14.1 –"),
    (dict(method="SVD-LLM", weight_bits="16", protocol="15% pruning"), "13.2 13.3 –"),
    (awq, "5.8 5.6 –"),
    (hqq, "5.7 6.0 –"),
    (u0, "4.1 3.9 4.1"),
    (u35, "2.8 2.7 2.9"),
], benchmark="Compressed model storage", metric="model size", direction="lower", unit="GB")

def timing(i, j):
    return [dict(models[idx], metric=m) for idx in (i, j) for m in ("TPOT", "TTLT")]

latency = dict(unit="ms", direction="lower", notes="20 profiles after 5 warmups.")
table(10, "Table 7", timing(1, 4), [
    (fp, "25.0 26653.8 24.4 25889.4"),
    (awq, "11.4 10130.4 - -"),
    (hqq, "10.2 11639.5 - -"),
    (u0, "9.0 9095.7 8.2 9944.6"),
    (u35, "7.3 6955.6 6.8 8105.4"),
], benchmark="Generation (1k+1k)", hardware="A6000", **latency)
table(10, "Table 8", timing(2, 5), [
    (fp, "OOM OOM OOM OOM"),
    (hqq, "129.8 38567.9 - -"),
    (u0, "75.8 19447.0 81.6 21139.1"),
    (u35, "55.5 13792.0 58.2 14892.5"),
], benchmark="Generation (256+256)", hardware="Orin Nano 8GB", **latency)
table(10, "Table 9", pair, [
    (fp, "25.0 23.2"),
    (dict(weight_bits="16", protocol="25% pruning, unfused"), "20.2 18.7"),
    (dict(weight_bits="16", protocol="25% pruning, fused"), "19.3 17.9"),
    (dict(weight_bits="4", protocol="0% pruning, unfused"), "9.9 9.1"),
    (dict(weight_bits="4", protocol="0% pruning, fused"), "9.0 8.3"),
    (dict(weight_bits="4", protocol="25% pruning, unfused"), "8.6 7.9"),
    (dict(weight_bits="4", protocol="25% pruning, fused"), "7.7 7.1"),
], method="UniQL", metric="TPOT", benchmark="Fused RoPE generation", hardware="A6000", **latency)

table(10, "Table 10", pair, [
    (fp, "74.0 72.4"),
    (dict(weight_bits="16", training="No FT", format="No PTQ or QSVD"), "67.0 62.1"),
    (dict(weight_bits="16", training="FT", format="No PTQ or QSVD"), "69.6 65.8"),
    (dict(weight_bits="4", training="No FT", format="PTQ without QSVD"), "55.2 56.1"),
    (dict(weight_bits="4", training="No FT", format="PTQ + QSVD"), "65.0 60.7"),
    (dict(weight_bits="4", training="FT", format="PTQ without QSVD"), "60.2 61.0"),
    (dict(weight_bits="4", training="FT", format="PTQ + QSVD"), "67.7 64.0"),
], method="UniQL", protocol="25% pruning", **accuracy)
coverage("Main Tables 2–4 and 6–10. Table 2 uses the printed model columns for the 15% FT row. Pseudoinverse timing, compression durations, figures and appendix excluded.")
