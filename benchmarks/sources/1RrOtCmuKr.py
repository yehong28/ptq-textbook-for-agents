# 1RrOtCmuKr  Published as a conference paper at ICLR 2024

table(8, "Table 5", [
    {"metric":"Accuracy","direction":"higher","unit":"%"},
], [
    ({"method":"DFQ","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "0.442"),
    ({"method":"SQuant","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "19.532"),
    ({"method":"PowerQuant","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "3.909"),
    ({"method":"RED++","protocol":"Compression rate 5.33"}, "14.124"),
    ({"method":"JLCM (init)","protocol":"Compression rate 5.33"}, "41.133"),
    ({"method":"JLCM (init)","protocol":"Compression rate 7.5"}, "20.555"),
    ({"method":"AdaRound","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "19.634"),
    ({"method":"BrecQ","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "52.943"),
    ({"method":"NUPES","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "53.000"),
    ({"method":"JLCM","protocol":"Compression rate 5.33"}, "62.939"),
    ({"method":"JLCM","protocol":"Compression rate 7.5"}, "41.779"),
],
    benchmark="ImageNet",
    model="Resnet 18")

table(8, "Table 5", [
    {"metric":"Accuracy","direction":"higher","unit":"%"},
], [
    ({"method":"DFQ","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "11.678"),
    ({"method":"SQuant","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "13.804"),
    ({"method":"PowerQuant","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "75.330"),
    ({"method":"RED++","protocol":"Compression rate 5.33"}, "75.743"),
    ({"method":"JLCM (init)","protocol":"Compression rate 5.33"}, "76.316"),
    ({"method":"JLCM (init)","protocol":"Compression rate 7.5"}, "60.691"),
    ({"method":"AdaRound","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "61.154"),
    ({"method":"BrecQ","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "73.123"),
    ({"method":"NUPES","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "77.231"),
    ({"method":"JLCM","protocol":"Compression rate 5.33"}, "80.558"),
    ({"method":"JLCM","protocol":"Compression rate 7.5"}, "69.996"),
],
    benchmark="ImageNet",
    model="ViT b16")

table(9, "Table 6", [
    {"metric":"CLIP Score","direction":"higher"},
], [
    ({"method":"Original"}, "28.5353"),
    ({"method":"DFQ","protocol":"Compression rate 3.9 (W4/A16)","weight_bits":"4","activation_bits":"16"}, "25.369"),
    ({"method":"SQuant","protocol":"Compression rate 3.9 (W4/A16)","weight_bits":"4","activation_bits":"16"}, "26.237"),
    ({"method":"PQuant","protocol":"Compression rate 3.9 (W4/A16)","weight_bits":"4","activation_bits":"16"}, "27.510"),
    ({"method":"RED++","protocol":"Compression rate 3.9"}, "27.498"),
    ({"method":"JLCM (init)","protocol":"Compression rate 3.9"}, "28.471"),
],
    model="Stable Diffusion 2.0",
    benchmark="DiffusionDB")

table(9, "Table 6", [
    {"benchmark":"Common sense reasoning","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Original"}, "56.140"),
    ({"method":"SQuant","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "32.725"),
    ({"method":"LLM.int8()","protocol":"Compression rate 2.14 (W8/A8)","weight_bits":"8","activation_bits":"8"}, "55.208"),
    ({"method":"PQuant","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "33.466"),
    ({"method":"RED++","protocol":"Compression rate 5.33"}, "36.430"),
    ({"method":"OPTQ","protocol":"Compression rate 5.33 (W3/A16)","weight_bits":"3","activation_bits":"16"}, "49.938"),
    ({"method":"AWQ","protocol":"Compression rate 5.8"}, "47.678"),
    ({"method":"SqueezeLLM","protocol":"Compression rate 5.8"}, "48.169"),
    ({"method":"JLCM (init)","protocol":"Compression rate 3.9"}, "56.153"),
    ({"method":"JLCM (init)","protocol":"Compression rate 5.33"}, "45.314"),
    ({"method":"JLCM","protocol":"Compression rate 5.33"}, "55.940"),
    ({"method":"JLCM","protocol":"Compression rate 7.0"}, "53.081"),
    ({"method":"JLCM (+ REx)","protocol":"Compression rate 6.95"}, "56.002"),
],
    model="Llama 7B")

coverage("Tables 5 and 6 include the ImageNet comparisons and both generative panels, including original scores from the captions. Compression rates are separate from operand widths. Memory, latency, initialization and optimization ablations are omitted.")
