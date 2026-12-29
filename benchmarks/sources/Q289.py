# Q289  Hierarchical Quantized Autoencoders

table(9, "Table 3", [
    {"metric":"Distortion (MSE)","direction":"lower"},
    {"metric":"rFID","direction":"lower"},
    {"metric":"Classification error","direction":"lower","unit":"%"},
], [
    ({"method":"No Compression","model":"No Compression"}, "0.000±0.000 0.0±0.0 3.13±0.00"),
    ({"method":"VQ-VAE","model":"VQ-VAE and hierarchical variants","format":"8-bit 1×1 latent"}, "0.040±0.001 85.9±2.0 21.6±2.56"),
    ({"method":"+ hierarchy (HAMs)","model":"VQ-VAE and hierarchical variants","format":"8-bit 1×1 latent"}, "0.090±0.004 45.6±3.9 29.9±3.04"),
    ({"method":"HAMs + GS","model":"VQ-VAE and hierarchical variants","format":"8-bit 1×1 latent"}, "0.108±0.009 38.6±3.1 51.1±6.28"),
    ({"method":"HAMs + MSE","model":"VQ-VAE and hierarchical variants","format":"8-bit 1×1 latent"}, "0.052±0.0004 36.0±1.0 11.1±0.46"),
    ({"method":"HAMs + GS + MSE","model":"VQ-VAE and hierarchical variants","format":"8-bit 1×1 latent"}, "0.054±0.0003 21.0±1.0 10.6±0.93"),
    ({"method":"+ probabilistic loss (HQA)","model":"VQ-VAE and hierarchical variants","format":"8-bit 1×1 latent"}, "0.053±0.0006 22.8±0.7 12.4±1.82"),
],
    benchmark="MNIST",
    split="Test, 10k samples",
    notes="95% confidence intervals from 10 runs.")

coverage("Table 3 covers the MNIST compression ablation and the uncompressed reference. The other tables primarily show image examples. Plots are excluded.")
