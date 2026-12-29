# Q507 | Deep Compression of Pre-trained Transformer Models

table(
    4, "Table 1",
    [
        {"model": "BERT-base","metric": "F1","direction": "higher","benchmark": "SQuAD1.1"},
        {"model": "Wav2vec2.0","metric": "WER","direction": "lower","benchmark": "Librispeech"},
        {"model": "ViT-base","metric": "Accuracy","direction": "higher","benchmark": "ImageNet1k"},
    ],
    [
        ({"method": "Zero alignment Yes","format": "Sparse INT4"}, "87.07 4.53 83.60"),
        ({"method": "Zero alignment NO","format": "Sparse INT4"}, "86.06 5.76 83.25"),
    ],
    unit="%",
)

table(
    6, "Table 2",
    [
        {"model": "BERT-base","metric": "F1","direction": "higher","benchmark": "SQuAD1.1"},
        {"model": "Wav2vec2.0","metric": "WER","direction": "lower","benchmark": "Librispeech"},
        {"model": "ViT-base","metric": "Accuracy","direction": "higher","benchmark": "ImageNet1k"},
    ],
    [
        ({"method": "MinMax","format": "INT8"}, "88.35 3.85 84.47"),
        ({"method": "PACT","format": "INT8"}, "87.89 4.05 83.98"),
    ],
    unit="%",
)

table(
    7, "Table 3",
    [
        {"model": "BERT-base","metric": "F1","direction": "higher","benchmark": "SQuAD1.1"},
        {"model": "Wav2vec2.0","metric": "WER","direction": "lower","benchmark": "Librispeech"},
        {"model": "ViT-base","metric": "Accuracy","direction": "higher","benchmark": "ImageNet1k"},
    ],
    [
        ({"method": "QAT","format": "INT8","checkpoint": "Pre-trained"}, "87.95 3.79 83.05"),
        ({"method": "QAT","format": "INT8","checkpoint": "FP32"}, "88.35 3.85 84.47"),
        ({"method": "QAT","format": "INT4","checkpoint": "Pre-trained"}, "86.68 5.02 82.75"),
        ({"method": "QAT","format": "INT4","checkpoint": "FP32"}, "87.86 4.56 83.49"),
        ({"method": "QAT","format": "INT8 + 50% sparsity","checkpoint": "FP32"}, "87.70 4.21 84.03"),
        ({"method": "QAT","format": "INT4 + 50% sparsity","checkpoint": "FP32"}, "86.75 5.09 82.66"),
        ({"method": "QAT","format": "INT4 + 50% sparsity","checkpoint": "Sparse INT8"}, "87.07 4.65 83.60"),
    ],
    unit="%",
)

table(
    9, "Table 4",
    [
        {"model": "BERT-base","metric": "F1","direction": "higher","benchmark": "SQuAD1.1"},
        {"model": "Wav2vec2.0","metric": "WER","direction": "lower","benchmark": "Librispeech"},
        {"model": "ViT-base","metric": "Accuracy","direction": "higher","benchmark": "ImageNet1k"},
    ],
    [
        ({"method": "FP32","format": "FP32","checkpoint": "Pre-trained"}, "88.69 4.20 84.12"),
        ({"method": "SAWB+ / MinMax","format": "INT8","checkpoint": "FP32"}, "88.35 3.85 82.47"),
        ({"method": "SAWB+ / MinMax","format": "INT8+50%Sp","checkpoint": "FP32"}, "87.70 4.21 84.03"),
        ({"method": "SAWB+ / PACT","format": "INT4","checkpoint": "FP32"}, "87.86 4.53 83.49"),
        ({"method": "SAWB+ / PACT","format": "INT4+50%Sp","checkpoint": "INT8+50%Sp"}, "87.07 4.65 83.60"),
    ],
    unit="%",
)

coverage("Extracted Table 1 (p. 4), Table 2 (p. 6), Table 3 (p. 7), Table 4 (p. 9). Table 4 prints ViT INT8 as 82.47, although Tables 2 and 3 print 84.47. The tables retain the printed absolute results separately. Parenthetical changes are omitted. Other tables, figures and appendix results remain outside this extraction.")
