# 9a4dEL5xo8  Under review as a conference paper at ICLR 2027

table(7, "Table 1", [
    {"benchmark":"Reported downstream average","metric":"Average accuracy","unit":"%","direction":"higher"},
], [
    ({"method":"Ours","format":"6-bit"}, "72.4"),
    ({"method":"TurboQuant","format":"6-bit"}, "31.9"),
    ({"method":"NVFP6","format":"6-bit"}, "29.6"),
    ({"method":"Ours","format":"4-bit"}, "60.4"),
    ({"method":"TurboQuant","format":"4-bit"}, "22.9"),
    ({"method":"MXFP4","format":"4-bit"}, "9.7"),
],
    model="Kimi-Linear-48B-A3B, Qwen3.5-35B-A3B and Qwen3.5-9B aggregate")

coverage("Only the 6-bit and 4-bit Avg. column of Table 1 is transcribed. The vertical task headers and floating-point and 8-bit rows are interleaved in extracted text, so they remain unverified. Ablations are excluded.")
