# Q247  RobuQ: Pushing DiTs to W1.58A2 via Robust Activation Quantization

table(7, "Table 1", [
    {"metric":"IS","direction":"higher"},
    {"metric":"FID","direction":"lower"},
    {"metric":"sFID","direction":"lower"},
    {"metric":"Precision","direction":"higher"},
], [
    ({"method":"FP","weight_bits":"32","activation_bits":"32"}, "239.50 6.62 21.10 0.7849"),
    ({"method":"BinaryDM†","weight_bits":"1.58","activation_bits":"4"}, "25.63 62.91 38.28 0.3765"),
    ({"method":"Bitnetv2","weight_bits":"1.58","activation_bits":"4"}, "44.32 41.59 34.09 0.5002"),
    ({"method":"Baseline","weight_bits":"1.58","activation_bits":"4"}, "95.07 20.82 27.53 0.6152"),
    ({"method":"RobuQ (w/o AMP)","weight_bits":"1.58","activation_bits":"4"}, "103.24 17.97 26.95 0.6577"),
    ({"method":"Baseline","weight_bits":"1.58","activation_bits":"3"}, "51.31 40.23 35.64 0.4946"),
    ({"method":"RobuQ (w/o AMP)","weight_bits":"1.58","activation_bits":"3"}, "83.84 24.44 29.18 0.6001"),
    ({"method":"RobuQ","weight_bits":"1.58","activation_bits":"3"}, "93.75 21.40 26.99 0.6190"),
    ({"method":"Baseline","weight_bits":"1.58","activation_bits":"2"}, "10.63 120.49 62.29 0.2091"),
    ({"method":"RobuQ (w/o AMP)","weight_bits":"1.58","activation_bits":"2"}, "45.65 43.31 38.89 0.4917"),
    ({"method":"RobuQ","weight_bits":"1.58","activation_bits":"2"}, "66.74 30.30 30.66 0.5680"),
],
    benchmark="ImageNet-1K",
    model="DiT-XL/2",
    protocol="256×256, steps= 50, cfg = 1.5",
    notes="† marks BinaryDM with ternarization.")

table(7, "Table 1", [
    {"metric":"IS","direction":"higher"},
    {"metric":"FID","direction":"lower"},
    {"metric":"sFID","direction":"lower"},
    {"metric":"Precision","direction":"higher"},
], [
    ({"method":"FP","weight_bits":"32","activation_bits":"32"}, "478.35 19.11 21.61 0.9298"),
    ({"method":"BinaryDM†","weight_bits":"1.58","activation_bits":"4"}, "115.52 17.08 23.15 0.7230"),
    ({"method":"Bitnetv2","weight_bits":"1.58","activation_bits":"4"}, "196.78 11.69 21.44 0.8370"),
    ({"method":"Baseline","weight_bits":"1.58","activation_bits":"4"}, "342.07 12.82 20.05 0.9092"),
    ({"method":"RobuQ (w/o AMP)","weight_bits":"1.58","activation_bits":"4"}, "349.22 12.64 19.69 0.9186"),
    ({"method":"Baseline","weight_bits":"1.58","activation_bits":"3"}, "254.92 10.83 21.68 0.8585"),
    ({"method":"RobuQ (w/o AMP)","weight_bits":"1.58","activation_bits":"3"}, "325.56 12.31 19.94 0.9053"),
    ({"method":"RobuQ","weight_bits":"1.58","activation_bits":"3"}, "342.94 12.71 19.87 0.9129"),
    ({"method":"Baseline","weight_bits":"1.58","activation_bits":"2"}, "20.65 75.02 35.81 0.2812"),
    ({"method":"RobuQ (w/o AMP)","weight_bits":"1.58","activation_bits":"2"}, "200.00 11.97 21.73 0.8188"),
    ({"method":"RobuQ","weight_bits":"1.58","activation_bits":"2"}, "273.58 11.06 21.57 0.8751"),
],
    benchmark="ImageNet-1K",
    model="DiT-XL/2",
    protocol="256×256, steps= 50, cfg = 4.0",
    notes="† marks BinaryDM with ternarization.")

table(7, "Table 1", [
    {"metric":"IS","direction":"higher"},
    {"metric":"FID","direction":"lower"},
    {"metric":"sFID","direction":"lower"},
    {"metric":"Precision","direction":"higher"},
], [
    ({"method":"FP","weight_bits":"32","activation_bits":"32"}, "479.72 19.67 22.94 0.9301"),
    ({"method":"BinaryDM†","weight_bits":"1.58","activation_bits":"4"}, "124.78 15.50 21.66 0.7575"),
    ({"method":"Bitnetv2","weight_bits":"1.58","activation_bits":"4"}, "206.28 11.72 20.62 0.8591"),
    ({"method":"Baseline","weight_bits":"1.58","activation_bits":"4"}, "344.43 13.92 20.75 0.9167"),
    ({"method":"RobuQ (w/o AMP)","weight_bits":"1.58","activation_bits":"4"}, "348.40 13.82 20.32 0.9225"),
    ({"method":"Baseline","weight_bits":"1.58","activation_bits":"3"}, "271.27 11.55 20.76 0.8876"),
    ({"method":"RobuQ (w/o AMP)","weight_bits":"1.58","activation_bits":"3"}, "333.62 13.65 20.75 0.9180"),
    ({"method":"RobuQ","weight_bits":"1.58","activation_bits":"3"}, "342.73 14.27 20.63 0.9247"),
    ({"method":"Baseline","weight_bits":"1.58","activation_bits":"2"}, "23.22 68.04 30.84 0.2999"),
    ({"method":"RobuQ (w/o AMP)","weight_bits":"1.58","activation_bits":"2"}, "220.47 11.17 20.10 0.8573"),
    ({"method":"RobuQ","weight_bits":"1.58","activation_bits":"2"}, "281.73 11.86 21.94 0.8922"),
],
    benchmark="ImageNet-1K",
    model="DiT-XL/2",
    protocol="256×256, steps= 150, cfg = 4.0",
    notes="† marks BinaryDM with ternarization.")

table(7, "Table 1", [
    {"metric":"IS","direction":"higher"},
    {"metric":"FID","direction":"lower"},
    {"metric":"sFID","direction":"lower"},
    {"metric":"Precision","direction":"higher"},
], [
    ({"method":"FP","weight_bits":"32","activation_bits":"32"}, "N/A 11.71 28.88 0.7526"),
    ({"method":"Bitnetv2","weight_bits":"1.58","activation_bits":"4"}, "N/A 66.55 64.49 0.3499"),
    ({"method":"Baseline","weight_bits":"1.58","activation_bits":"4"}, "N/A 34.32 44.37 0.5771"),
    ({"method":"RobuQ (w/o AMP)","weight_bits":"1.58","activation_bits":"4"}, "N/A 25.62 37.15 0.6228"),
    ({"method":"Baseline","weight_bits":"1.58","activation_bits":"3"}, "N/A 35.11 43.07 0.5988"),
    ({"method":"RobuQ","weight_bits":"1.58","activation_bits":"3"}, "N/A 28.11 38.43 0.6128"),
    ({"method":"Baseline","weight_bits":"1.58","activation_bits":"2"}, "N/A 59.50 62.58 0.4159"),
    ({"method":"RobuQ","weight_bits":"1.58","activation_bits":"2"}, "N/A 38.13 42.29 0.5568"),
],
    benchmark="FFHQ",
    model="DiT-XL/2",
    protocol="256×256, steps= 50, Uncondition",
    notes="† marks BinaryDM with ternarization.")

coverage("Table 1 covers four sampling settings, all methods and metrics. Component and deployment studies are outside this extraction.")
