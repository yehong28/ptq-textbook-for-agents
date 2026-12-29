# 1911.03604  A SIMPLIFIED FULLY QUANTIZED TRANSFORMER FOR END-TO-END SPEECH

table(3, "Table 1", [
    {"split":"dev-clean"},
    {"split":"dev-other"},
    {"split":"test-clean"},
    {"split":"test-other"},
], [
    ({"model":"Conv-Context 315M","method":"Conv-Context"}, "4.8 12.7 4.7 12.9"),
    ({"model":"Conv-Context 138M","method":"Conv-Context"}, "5.6 14.5 5.7 15.3"),
    ({"model":"Conv-Context 52M","method":"Conv-Context"}, "5.3 14.9 5.7 14.8"),
],
    benchmark="LibriSpeech",
    metric="WER",
    direction="lower",
    unit="%")

table(3, "Table 2", [
    {"split":"dev-clean"},
    {"split":"dev-other"},
    {"split":"test-clean"},
    {"split":"test-other"},
], [
    ({"model":"Conv-Context","method":"Full-precision"}, "5.3 14.9 5.7 14.8"),
    ({"model":"Proposed","method":"Full-precision"}, "5.6 14.2 5.5 14.8"),
    ({"model":"Proposed + Pos. enc.","method":"Full-precision"}, "6.0 14.6 6.0 14.5"),
],
    benchmark="LibriSpeech",
    metric="WER",
    direction="lower",
    unit="%")

table(3, "Table 3", [
    {"split":"dev-clean"},
    {"split":"dev-other"},
    {"split":"test-clean"},
    {"split":"test-other"},
], [
    ({"method":"Full-precision"}, "5.6 14.2 5.5 14.8"),
    ({"method":"Post-training quant"}, "5.6 14.6 5.6 15.1"),
    ({"method":"Quant-aware training"}, "5.4 14.5 5.5 15.2"),
],
    benchmark="LibriSpeech",
    metric="WER",
    direction="lower",
    unit="%",
    model="Proposed Transformer without positional encodings or decoder-side convolutions")

coverage("Tables 1–3 include all four WER splits for architecture and quantization comparisons. Parameter counts and qualitative examples are excluded.")
