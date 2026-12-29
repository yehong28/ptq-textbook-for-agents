# Q368  Autoregressive Image Generation without Vector Quantization

table(7, "Table 1", [
    {"prompt":"w/o CFG","metric":"FID","direction":"lower"},
    {"prompt":"w/o CFG","metric":"IS","direction":"higher"},
    {"prompt":"w/ CFG","metric":"FID","direction":"lower"},
    {"prompt":"w/ CFG","metric":"IS","direction":"higher"},
], [
    ({"model":"AR-L","method":"CrossEnt","format":"VQ-16 discrete","protocol":"raster, causal, # predictions 1"}, "19.58 60.8 4.92 227.3"),
    ({"model":"AR-L","method":"Diff Loss","format":"KL-16 continuous","protocol":"raster, causal, # predictions 1"}, "19.23 62.3 4.69 244.6"),
    ({"model":"MAR-L","method":"CrossEnt","format":"VQ-16 discrete","protocol":"rand, causal, # predictions 1"}, "16.22 81.3 4.36 222.7"),
    ({"model":"MAR-L","method":"Diff Loss","format":"KL-16 continuous","protocol":"rand, causal, # predictions 1"}, "13.07 91.4 4.07 232.4"),
    ({"model":"MAR-L","method":"CrossEnt","format":"VQ-16 discrete","protocol":"rand, bidirect, # predictions 1"}, "8.75 149.6 3.50 280.9"),
    ({"model":"MAR-L","method":"Diff Loss","format":"KL-16 continuous","protocol":"rand, bidirect, # predictions 1"}, "3.43 203.1 1.84 292.7"),
    ({"model":"MAR (default)-L","method":"CrossEnt","format":"VQ-16 discrete","protocol":"rand, bidirect, # predictions >1"}, "8.79 146.1 3.69 278.4"),
    ({"model":"MAR (default)-L","method":"Diff Loss","format":"KL-16 continuous","protocol":"rand, bidirect, # predictions >1"}, "3.50 201.4 1.98 290.3"),
],
    benchmark="ImageNet 256×256",
    training="400 epochs")

coverage("Table 1 gives paired VQ-16 and KL-16 tokenizer experiments with different losses. Tokenizer and loss vary together. Additional diffusion loss settings and system-level results are excluded.")
