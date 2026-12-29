# Q456 | Adaptive Quantization in Generative Flow Networks for Probabilistic Sequential Prediction

table(
    8, "Table 1",
    [
        {"metric": "CRPS","direction": "lower"},
        {"metric": "WQL","direction": "lower"},
        {"metric": "MASE","direction": "lower"},
    ],
    [
        ({"model": "Temporal GFN (Adaptive K20)","method": "Temporal GFN (Adaptive K20)"}, "0.1674 0.2273 0.8938"),
        ({"model": "Temporal GFN (Fixed K20)","method": "Temporal GFN (Fixed K20)"}, "0.1781 0.2401 0.9363"),
        ({"model": "Temporal GFN (Learned Pol. Adapt K10)","method": "Temporal GFN (Learned Pol. Adapt K10)"}, "0.1453 0.2137 1.0345"),
        ({"model": "PPO","method": "PPO"}, "0.2299 0.3013 1.1759"),
        ({"model": "SAC","method": "SAC"}, "0.2423 0.3227 1.2491"),
        ({"model": "MCMC","method": "MCMC"}, "0.2673 0.3522 1.3523"),
    ],
    benchmark="Benchmark I",
    protocol="Aggregate performance vs. RL/MCMC",
)

table(
    8, "Table 2",
    [
        {"metric": "CRPS","direction": "lower"},
        {"metric": "WQL","direction": "lower"},
        {"metric": "MASE","direction": "lower"},
        {"metric": "Calibration error","direction": "lower"},
        {"metric": "Multimodality","direction": "higher"},
    ],
    [
        ({"model": "Temporal GFN","method": "Temporal GFN","protocol": "Zero-Shot / In-Domain"}, "0.1542 0.2158 0.9378 0.0348 0.8762"),
        ({"model": "Lag-Llama","method": "Lag-Llama","protocol": "Zero-Shot / Pretrained"}, "0.1675 0.2401 0.9532 0.0623 0.7234"),
        ({"model": "Chronos (Base)","method": "Chronos (Base)","protocol": "Zero-Shot / Pretrained"}, "0.1731 0.2534 1.0273 0.0571 0.6957"),
        ({"model": "MOREI (Base)","method": "MOREI (Base)","protocol": "Task-Specific Trained"}, "0.1859 0.2678 1.0871 0.0745 0.6182"),
        ({"model": "TimeFM","method": "TimeFM","protocol": "Task-Specific Trained"}, "0.2076 0.2846 1.1258 0.1183 0.3012"),
        ({"model": "Temporal GFN (Learned Pol.)","method": "Temporal GFN (Learned Pol.)","protocol": "In-Domain"}, "0.1453 0.2137 1.0345 - -"),
    ],
    benchmark="Benchmark I and II aggregates",
    notes="The combined table labels the applicable in-domain or zero-shot protocol by row.",
)

coverage("Extracted Table 1 (p. 8), Table 2 (p. 8). Adaptive trajectory quantization and forecasting comparisons. Derived gains and configuration ablations are excluded. Other tables, figures and appendix results remain outside this extraction.")
