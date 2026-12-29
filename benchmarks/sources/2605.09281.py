# TileQ
models = ["DeepSeek-MoE-16B","Mixtral-8x7B","Qwen1.5-MoE-A2.7B","Qwen3-30B-A3B"]
ppl = dict(benchmark="WikiText-2",metric="perplexity", direction="lower")
tasks = [ppl] + [dict(benchmark=b,metric="accuracy",direction="higher")
                  for b in ["ARC-Challenge","ARC-Easy","PIQA","WinoGrande","MMLU","HellaSwag"]]
table(7,"Table 1",[dict(t,weight_bits=b,protocol=b+"-bit panel") for b in ("2","3") for t in tasks],[
    (dict(model=models[0], method="FP16", weight_bits="16"), "6.11 45.1 75.9 78.6 70.5 45.1 59.7 6.11 45.1 75.9 78.6 70.5 45.1 59.7"),
    (dict(model=models[0], method="GPTQ"), "24.1 24.4 50.2 66.5 53.3 25.3 45.3 7.17 32.3 66.7 76.1 67.9 37.3 53.7"),
    (dict(model=models[0], method="GPTVQ"), "7.32 35.5 70.1 75.2 66.6 35.3 51.1 6.53 37.2 70.2 77.1 68.6 42.5 56.9"),
    (dict(model=models[0], method="MOEQ"), "1e3 24.9 30.2 35.3 32.1 26.2 28.2 7.78 37.6 69.2 74.3 62.1 41.2 45.8"),
    (dict(model=models[0], method="LOPRO"), "7.03 38.3 72.5 75.8 68.4 38.2 52.5 6.19 42.6 74.8 78.7 69.8 45.1 58.8"),
    (dict(model=models[0], method="TILEQs"), "7.06 38.1 72.7 76.1 68.5 37.9 52.2 6.24 43.2 75.0 78.6 69.9 44.3 58.3"),
    (dict(model=models[0], method="TILEQv"), "6.71 40.2 73.3 76.2 68.8 39.1 53.0 6.23 43.2 74.9 78.8 70.3 44.4 58.6"),
    (dict(model=models[1], method="FP16", weight_bits="16"), "3.87 61.9 87.3 83.7 77.1 71.2 67.3 3.87 61.9 87.3 83.7 77.1 71.2 67.3"),
    (dict(model=models[1], method="GPTQ"), "15.3 26.5 35.6 53.0 49.3 24.3 28.2 4.72 52.4 69.3 79.1 74.4 58.4 44.8"),
    (dict(model=models[1], method="GPTVQ"), "5.28 42.0 71.6 75.9 66.5 58.9 55.4 4.27 54.9 72.9 82.6 74.8 65.9 63.1"),
    (dict(model=models[1], method="MOEQ"), "13.4 38.9 49.8 60.3 49.9 44.2 40.5 5.45 57.4 80.2 78.9 71.9 63.4 60.1"),
    (dict(model=models[1], method="LOPRO"), "5.01 55.3 82.5 80.6 74.9 63.7 60.2 4.13 60.3 85.9 82.7 76.2 69.2 66.2"),
    (dict(model=models[1], method="TILEQs"), "4.98 55.5 82.8 80.9 75.1 63.8 60.3 4.10 60.4 86.1 82.9 76.4 69.4 66.4"),
    (dict(model=models[1], method="TILEQv"), "4.78 56.3 83.8 80.5 74.8 64.4 61.4 4.13 61.4 86.1 82.8 77.2 69.2 66.6"),
    (dict(model=models[2], method="FP16", weight_bits="16"), "6.79 41.6 72.9 79.6 69.1 61.2 59.3 6.79 41.6 72.9 79.6 69.1 61.2 59.3"),
    (dict(model=models[2], method="GPTQ"), "12.5 29.4 42.7 50.2 53.2 25.2 30.1 7.98 33.4 64.3 77.1 64.5 51.5 52.2"),
    (dict(model=models[2], method="GPTVQ"), "8.12 34.1 68.4 71.4 62.5 53.9 49.8 7.1 38.8 71.2 78.4 68.3 59.6 57.7"),
    (dict(model=models[2], method="MOEQ"), "5e5 34.9 34.8 59.0 58.2 48.4 38.5 8.21 32.6 63.6 76.2 63.8 50.1 50.4"),
    (dict(model=models[2], method="LOPRO"), "7.52 39.9 72.7 77.6 68.2 56.8 53.4 6.94 40.1 72.9 78.8 69.4 60.8 57.6"),
    (dict(model=models[2], method="TILEQs"), "7.56 39.6 72.5 77.8 68.9 57.5 54.1 6.94 40.3 72.9 79.1 69.4 61.0 58.0"),
    (dict(model=models[2], method="TILEQv"), "7.35 40.2 73.4 78.5 68.6 58.8 55.5 6.93 40.1 74.1 80.0 68.6 60.3 58.3"),
    (dict(model=models[3], method="FP16", weight_bits="16"), "8.07 52.6 79.2 79.7 70.3 79.6 58.8 8.07 52.6 79.2 79.7 70.3 79.6 58.8"),
    (dict(model=models[3], method="GPTQ"), "14.6 31.1 54.4 68.9 57.2 53.1 43.2 9.42 44.0 70.3 75.1 63.4 72.2 50.1"),
    (dict(model=models[3], method="GPTVQ"), "11.8 34.1 58.5 70.7 61.2 61.5 47.9 8.7 47.9 73.1 76.5 66.2 76.1 54.1"),
    (dict(model=models[3], method="MOEQ"), "3e4 26.6 29.8 50.5 49.8 41.4 28.5 28.1 37.8 30.6 59.4 55.3 60.1 43.2"),
    (dict(model=models[3], method="LOPRO"), "11.1 34.4 58.3 71.5 62.9 62.9 48.0 8.57 50.2 75.4 77.4 68.7 77.7 56.1"),
    (dict(model=models[3], method="TILEQs"), "11.3 34.6 58.4 71.8 63.1 62.9 48.3 8.58 50.3 76.3 77.3 68.9 77.9 56.9"),
    (dict(model=models[3], method="TILEQv"), "10.1 42.2 70.4 74.1 65.7 71.3 50.8 8.64 50.8 76.6 77.0 68.2 77.3 56.8"),
],notes="Nominal precision. The table gives extra overhead bits separately.")
table(8,"Table 3",[dict(t,weight_bits=b) for b in ("2","3") for t in [ppl,dict(benchmark="Downstream tasks",metric="accuracy",direction="higher")]], [
    (dict(method="TILEQv", protocol="Full"), "7.35 62.5 6.93 63.6"),
    (dict(method="TILEQv", protocol="Ablate Vector Q"), "7.56 61.6 6.94 63.5"),
    (dict(method="TILEQv", protocol="Ablate Rotation"), "7.6 61.8 6.97 63.5"),
    (dict(method="TILEQv", protocol="Ablate 2D-Tiling"), "7.49 61.6 6.94 63.5"),
    (dict(method="TILEQv", protocol="Ablate LoRa"), "12.5 38.5 7.98 57.2"),
],model=models[2],notes="Headers include both 2 and 3 bits although the caption mentions only 2 bits.")
table(8,"Table 4",[dict(metric=m) for m in ["Total","Tiling","Quantization"]],[
    (dict(model=models[0]), "1.60 0.10 1.50"),
    (dict(model=models[1]), "2.22 0.22 2.00"),
    (dict(model=models[2]), "1.52 0.12 1.40"),
    (dict(model=models[3]), "5.70 0.20 5.50"),
],benchmark="Time cost",unit="hours",method="TileQ",direction="lower")
coverage("Tables 1, 3 and 4. Table 2 describes architectures. Omits ancillary bit counts and plots.")
