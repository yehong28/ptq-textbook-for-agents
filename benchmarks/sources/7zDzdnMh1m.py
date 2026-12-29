# 7zDzdnMh1m  Under review as a conference paper at ICLR 2027

table(6, "Table 1", [
    {"metric":"Task-specific VBench mean","direction":"higher"},
    {"metric":"PSNR","direction":"higher"},
    {"metric":"SSIM","direction":"higher"},
    {"metric":"LPIPS","direction":"lower"},
    {"metric":"Density","direction":"lower","unit":"%"},
    {"metric":"Speedup","direction":"higher","unit":"×"},
], [
    ({"model":"Wan 2.1 14B (720p, Image to Video)","method":"Dense"}, "0.8353 – – – 100 1.00"),
    ({"model":"Wan 2.1 14B (720p, Image to Video)","method":"SVG2"}, "0.8351 25.84 0.821 0.105 29.89 1.12"),
    ({"model":"Wan 2.1 14B (720p, Image to Video)","method":"MagCache"}, "0.8346 19.83 0.664 0.287 35.00 2.57"),
    ({"model":"Wan 2.1 14B (720p, Image to Video)","method":"TeaCache"}, "0.8361 22.55 0.752 0.160 40.00 2.72"),
    ({"model":"Wan 2.1 14B (720p, Image to Video)","method":"SeaCache"}, "0.8403 21.34 0.709 0.215 55.00 1.76"),
    ({"model":"Wan 2.1 14B (720p, Image to Video)","method":"TraceGate-F"}, "0.8436 24.07 0.790 0.133 8.46 3.36"),
    ({"model":"Wan 2.2 A14B (480p, Image to Video)","method":"Dense"}, "0.8220 – – – 100 1.00"),
    ({"model":"Wan 2.2 A14B (480p, Image to Video)","method":"SVG2"}, "0.8208 27.20 0.854 0.071 27.97 1.45"),
    ({"model":"Wan 2.2 A14B (480p, Image to Video)","method":"MagCache"}, "0.8185 22.11 0.725 0.153 47.50 2.03"),
    ({"model":"Wan 2.2 A14B (480p, Image to Video)","method":"TeaCache"}, "0.8201 22.29 0.729 0.145 95.00 1.11"),
    ({"model":"Wan 2.2 A14B (480p, Image to Video)","method":"SeaCache"}, "0.8182 22.63 0.742 0.142 69.70 1.39"),
    ({"model":"Wan 2.2 A14B (480p, Image to Video)","method":"TraceGate-Q"}, "0.8219 27.62 0.861 0.068 28.01 1.51"),
    ({"model":"Wan 2.2 A14B (480p, Image to Video)","method":"TraceGate-F"}, "0.8165 25.69 0.823 0.091 8.62 2.45"),
    ({"model":"HunyuanVideo 13B (720p, Text to Video)","method":"Dense"}, "0.7007 – – – 100 1.00"),
    ({"model":"HunyuanVideo 13B (720p, Text to Video)","method":"SVG2"}, "0.6984 29.93 0.908 0.085 23.94 1.13"),
    ({"model":"HunyuanVideo 13B (720p, Text to Video)","method":"MagCache"}, "0.7011 32.73 0.939 0.051 38.00 1.99"),
    ({"model":"HunyuanVideo 13B (720p, Text to Video)","method":"TeaCache"}, "0.7024 20.87 0.766 0.234 42.33 1.53"),
    ({"model":"HunyuanVideo 13B (720p, Text to Video)","method":"TraceGate-Q"}, "0.7086 32.49 0.936 0.047 31.05 2.17"),
    ({"model":"HunyuanVideo 13B (720p, Text to Video)","method":"TraceGate-F"}, "0.6974 31.39 0.924 0.060 11.54 3.02"),
],
    benchmark="VBench and dense-reference comparison",
    notes="Unweighted average over task-specific dimensions. Product quantization is used for shortlisting.")

coverage("Table 1 includes all three video backbones and their fidelity and efficiency data. Component experiments and feedback controls are excluded.")
