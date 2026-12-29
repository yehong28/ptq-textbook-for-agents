# QeRL: Beyond Efficiency - Quantization-enhanced Reinforcement Learning for LLMs
table(7, "Table 1", [dict(model=f"Qwen2.5-{m}-Instruct") for m in ["3B","7B"]], [
    (dict(method="BF16", format="BF16", training="No further training"), "61.2 76.3"),
    (dict(method="NF4", format="NF4", training="No further training"), "57.5 70.5"),
    (dict(method="MXFP4", format="MXFP4", training="No further training"), "59.8 71.3"),
    (dict(method="NVFP4", format="NVFP4", training="No further training"), "59.4 73.4"),
    (dict(method="BF16 Full", format="BF16", training="GRPO on GSM8K"), "84.4 91.2"),
    (dict(method="BF16 LoRA", format="BF16", training="GRPO on GSM8K"), "76.1 88.1"),
    (dict(method="NF4 LoRA", format="NF4", training="GRPO on GSM8K"), "76.1 85.0"),
    (dict(method="MXFP4 LoRA", format="MXFP4", training="GRPO on GSM8K"), "73.4 86.4"),
    (dict(method="NVFP4 LoRA", format="NVFP4", training="GRPO on GSM8K"), "83.3 88.5"),
    (dict(method="NVFP4 LoRA + AQN", format="NVFP4", training="GRPO on GSM8K"), "83.7 90.8"),
], benchmark="GSM8K",metric="accuracy",direction="higher")
table(8, "Table 2", [dict(benchmark=b) for b in ["MATH 500","AIME 24","AIME 25","AMC 23","Average"]], [
    (dict(method="BF16", model="Qwen2.5-7B-Instruct",training="No further training"), "74.8 9.2 6.6 25.0 28.9"),
    (dict(method="NVFP4", model="Qwen2.5-7B-Instruct",training="No further training"), "73.7 8.3 3.3 17.5 25.7"),
    (dict(method="BF16 Full", model="Qwen2.5-7B-Instruct",training="DAPO on BigMath"), "77.4 16.7 10.0 45.0 37.3"),
    (dict(method="BF16 LoRA", model="Qwen2.5-7B-Instruct",training="DAPO on BigMath"), "77.0 13.3 10.0 42.5 35.7"),
    (dict(method="NVFP4 LoRA", model="Qwen2.5-7B-Instruct",training="DAPO on BigMath"), "76.8 13.7 10.0 47.5 37.0"),
    (dict(method="NVFP4 LoRA + AQN", model="Qwen2.5-7B-Instruct",training="DAPO on BigMath"), "77.4 15.5 10.0 42.5 36.4"),
    (dict(method="BF16", model="Qwen2.5-14B-Instruct",training="No further training"), "78.6 11.3 9.2 45.0 36.0"),
    (dict(method="NVFP4", model="Qwen2.5-14B-Instruct",training="No further training"), "76.4 11.2 8.3 40.0 34.0"),
    (dict(method="BF16 Full", model="Qwen2.5-14B-Instruct",training="DAPO on BigMath"), "83.2 20.0 15.1 55.0 43.3"),
    (dict(method="BF16 LoRA", model="Qwen2.5-14B-Instruct",training="DAPO on BigMath"), "81.0 14.0 13.3 52.5 40.2"),
    (dict(method="NVFP4 LoRA", model="Qwen2.5-14B-Instruct",training="DAPO on BigMath"), "79.4 16.7 13.3 52.5 40.5"),
    (dict(method="NVFP4 LoRA + AQN", model="Qwen2.5-14B-Instruct",training="DAPO on BigMath"), "80.2 17.5 12.6 57.5 42.0"),
    (dict(method="BF16", model="Qwen2.5-32B-Instruct",training="No further training"), "81.4 14.0 10.8 52.5 39.7"),
    (dict(method="NVFP4", model="Qwen2.5-32B-Instruct",training="No further training"), "80.6 11.3 10.0 45.0 36.7"),
    (dict(method="BF16 Full", model="Qwen2.5-32B-Instruct",training="DAPO on BigMath"), "84.0 20.0 23.3 57.5 46.2"),
    (dict(method="BF16 LoRA", model="Qwen2.5-32B-Instruct",training="DAPO on BigMath"), "83.6 16.7 13.3 55.0 42.2"),
    (dict(method="NVFP4 LoRA", model="Qwen2.5-32B-Instruct",training="DAPO on BigMath"), "81.6 16.7 15.0 52.5 41.4"),
    (dict(method="NVFP4 LoRA + AQN", model="Qwen2.5-32B-Instruct",training="DAPO on BigMath"), "83.3 16.7 19.2 63.3 45.6"),
],metric="score",direction="higher")
table(9, "Table 3", [dict(metric="model size",unit="GB",direction="lower")] + [
        dict(protocol=f"Batch size {b}",metric="training speedup",unit="×") for b in [2,4,8]], [
    (dict(model="Qwen2.5-7B-Instruct",method="LoRA",format="BF16"), "15.2 - - -"),
    (dict(model="Qwen2.5-7B-Instruct",method="QLoRA",format="NF4"), "5.7 0.8 0.8 0.7"),
    (dict(model="Qwen2.5-7B-Instruct",method="QeRL",format="NVFP4"), "5.9 1.5 1.4 1.2"),
    (dict(model="Qwen2.5-14B-Instruct",method="LoRA",format="BF16"), "29.6 - - -"),
    (dict(model="Qwen2.5-14B-Instruct",method="QLoRA",format="NF4"), "10.2 0.9 0.7 0.7"),
    (dict(model="Qwen2.5-14B-Instruct",method="QeRL",format="NVFP4"), "10.6 1.4 1.2 1.2"),
], benchmark="GRPO training step", hardware="NVIDIA H100-80GB",direction="higher", notes="Input 256 tokens, max completion 2048.")
table(9, "Table 4", [dict(metric=m) for m in ["Rollout","Reward","Update","Move Model","Total"]], [
    (dict(model="Qwen2.5-7B-Instruct",method="BF16 LoRA"), "6.28 0.05 0.30 0.57 7.20"),
    (dict(model="Qwen2.5-7B-Instruct",method="QLoRA"), "9.48 0.06 0.74 0.15 10.43"),
    (dict(model="Qwen2.5-7B-Instruct",method="QeRL"), "4.00 0.05 0.53 0.14 4.75"),
    (dict(model="Qwen2.5-14B-Instruct",method="BF16 LoRA"), "10.24 0.01 0.51 0.68 11.45"),
    (dict(model="Qwen2.5-14B-Instruct",method="QLoRA"), "12.30 0.01 1.05 0.21 13.56"),
    (dict(model="Qwen2.5-14B-Instruct",method="QeRL"), "6.62 0.01 0.96 0.27 7.85"),
], benchmark="GRPO training step", unit="s", hardware="NVIDIA H100-80GB", direction="lower",protocol="Input 256 tokens, max completion 2048")
table(10, "Table 5", [dict(benchmark=b) for b in ["SafeRLHF-QA","CommonsenseQA"]], [
    (dict(method="BF16"), "78.4 66.9"),
    (dict(method="BF16 Full",training="GRPO"), "87.2 79.2"),
    (dict(method="BF16 LoRA",training="GRPO"), "83.5 73.5"),
    (dict(method="QeRL",training="GRPO",format="NVFP4"), "85.3 73.2"),
], model="Qwen2.5-3B-Instruct",metric="accuracy",direction="higher")
coverage("Tables 1–5 absolute task scores, model size, speedups and timing breakdown. Excludes score deltas and curves.")
