# Q379 | BitsFusion: 1.99 bits Weight Quantization of Diffusion Model

table(
    8, "Table 3",
    [
        {"metric": "CLIP score","direction": "higher"},
    ],
    [
        ({"method": "SD-v1.5","format": "32 bits"}, "0.3175"),
        ({"method": "LSQ","format": "2 bits"}, "0.2849"),
        ({"method": "Q-Diffusion","format": "4 bits"}, "0.3137"),
        ({"method": "EfficientDM","format": "2 bits"}, "0.2918"),
        ({"method": "Apple-MBP","format": "2 bits"}, "0.3023"),
        ({"method": "Ours","format": "1.99 bits"}, "0.3212"),
    ],
    model="SD-v1.5",
    benchmark="1K PartiPrompts",
)

coverage("Extracted Table 3 (p. 8). The bit-width column includes the 1.99-bit result as printed. Component and hyperparameter ablations are omitted. Other tables, figures and appendix results remain outside this extraction.")
