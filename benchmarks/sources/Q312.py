# Q312  BiT: Robustly Binarized Multi-distilled Transformer

table(7, "Table 1", [
    {"benchmark":"MNLI-m","metric":"GLUE score","unit":"%","direction":"higher"},
    {"benchmark":"MNLI-mm","metric":"GLUE score","unit":"%","direction":"higher"},
    {"benchmark":"QQP","metric":"GLUE score","unit":"%","direction":"higher"},
    {"benchmark":"QNLI","metric":"GLUE score","unit":"%","direction":"higher"},
    {"benchmark":"SST-2","metric":"GLUE score","unit":"%","direction":"higher"},
    {"benchmark":"CoLA","metric":"GLUE score","unit":"%","direction":"higher"},
    {"benchmark":"STS-B","metric":"GLUE score","unit":"%","direction":"higher"},
    {"benchmark":"MRPC","metric":"GLUE score","unit":"%","direction":"higher"},
    {"benchmark":"RTE","metric":"GLUE score","unit":"%","direction":"higher"},
    {"benchmark":"GLUE","metric":"Average","unit":"%","direction":"higher"},
], [
    ({"method":"BERT","format":"E-W-A 32-32-32","weight_bits":"32","activation_bits":"32"}, "84.9 85.5 91.4 92.1 93.2 59.7 90.1 86.3 72.2 83.9"),
    ({"method":"Q-BERT","format":"E-W-A 2-8-8","weight_bits":"8","activation_bits":"8","training":"Without data augmentation"}, "76.6 77.0 – – 84.6 – – 68.3 52.7 –"),
    ({"method":"Q2BERT","format":"E-W-A 2-8-8","weight_bits":"8","activation_bits":"8","training":"Without data augmentation"}, "47.2 47.3 67.0 61.3 80.6 0 4.4 68.4 52.7 47.7"),
    ({"method":"TernaryBERT","format":"E-W-A 2-2-8","weight_bits":"2","activation_bits":"8","training":"Without data augmentation"}, "83.3 83.3 90.1 – – 50.7 – 87.5 68.2 –"),
    ({"method":"BinaryBERT","format":"E-W-A 1-1-8","weight_bits":"1","activation_bits":"8","training":"Without data augmentation"}, "84.2 84.7 91.2 91.5 92.6 53.4 88.6 85.5 72.2 82.7"),
    ({"method":"BinaryBERT","format":"E-W-A 1-1-4","weight_bits":"1","activation_bits":"4","training":"Without data augmentation"}, "83.9 84.2 91.2 90.9 92.3 44.4 87.2 83.3 65.3 79.9"),
    ({"method":"BinaryBERT","format":"E-W-A 1-1-2","weight_bits":"1","activation_bits":"2","training":"Without data augmentation"}, "62.7 63.9 79.9 52.6 82.5 14.6 6.5 68.3 52.7 53.7"),
    ({"method":"BinaryBERT","format":"E-W-A 1-1-1","weight_bits":"1","activation_bits":"1","training":"Without data augmentation"}, "35.6 35.3 66.2 51.5 53.2 0 6.1 68.3 52.7 41.0"),
    ({"method":"BiBERT","format":"E-W-A 1-1-1","weight_bits":"1","activation_bits":"1","training":"Without data augmentation"}, "66.1 67.5 84.8 72.6 88.7 25.4 33.6 72.5 57.4 63.2"),
    ({"method":"BiT ‡","format":"E-W-A 1-1-4","weight_bits":"1","activation_bits":"4","training":"Without data augmentation"}, "83.6 84.4 87.8 91.3 91.5 42.0 86.3 86.8 66.4 79.5"),
    ({"method":"BiT ‡","format":"E-W-A 1-1-2","weight_bits":"1","activation_bits":"2","training":"Without data augmentation"}, "82.1 82.5 87.1 89.3 90.8 32.1 82.2 78.4 58.1 75.0"),
    ({"method":"BiT ‡","format":"E-W-A 1-1-1","weight_bits":"1","activation_bits":"1","training":"Without data augmentation"}, "77.1 77.5 82.9 85.7 87.7 25.1 71.1 79.7 58.8 71.0"),
    ({"method":"BiT","format":"E-W-A 1-1-1","weight_bits":"1","activation_bits":"1","training":"Without data augmentation"}, "79.5 79.4 85.4 86.4 89.9 32.9 72.0 79.9 62.1 73.5"),
    ({"method":"TernaryBERT","format":"E-W-A 2-2-8","weight_bits":"2","activation_bits":"8","training":"With data augmentation"}, "83.3 83.3* 90.1* 90.0 92.9 47.8 84.3 82.6 68.4 80.3"),
    ({"method":"BinaryBERT","format":"E-W-A 1-1-8","weight_bits":"1","activation_bits":"8","training":"With data augmentation"}, "84.2 84.7* 91.2* 91.6 93.2 55.5 89.2 86.0 74.0 83.3"),
    ({"method":"BinaryBERT","format":"E-W-A 1-1-4","weight_bits":"1","activation_bits":"4","training":"With data augmentation"}, "83.9 84.2* 91.2* 91.4 93.7 53.3 88.6 86.0 71.5 82.6"),
    ({"method":"BinaryBERT","format":"E-W-A 1-1-2","weight_bits":"1","activation_bits":"2","training":"With data augmentation"}, "62.7 63.9* 79.9* 51.0 89.6 33.0 11.4 71.0 55.9 57.6"),
    ({"method":"BinaryBERT","format":"E-W-A 1-1-1","weight_bits":"1","activation_bits":"1","training":"With data augmentation"}, "35.6 35.3* 66.2* 66.1 78.3 7.3 22.1 69.3 57.7 48.7"),
    ({"method":"BiBERT","format":"E-W-A 1-1-1","weight_bits":"1","activation_bits":"1","training":"With data augmentation"}, "66.1 67.5* 84.8* 76.0 90.9 37.8 56.7 78.8 61.0 68.8"),
    ({"method":"BiT ‡","format":"E-W-A 1-1-2","weight_bits":"1","activation_bits":"2","training":"With data augmentation"}, "82.1 82.5* 87.1* 88.8 92.5 43.2 86.3 90.4 72.9 80.4"),
    ({"method":"BiT ‡","format":"E-W-A 1-1-1","weight_bits":"1","activation_bits":"1","training":"With data augmentation"}, "77.1 77.5* 82.9* 85.0 91.5 32.0 84.1 88.0 67.5 76.0"),
    ({"method":"BiT","format":"E-W-A 1-1-1","weight_bits":"1","activation_bits":"1","training":"With data augmentation"}, "79.5 79.4* 85.4* 86.5 92.3 38.2 84.2 88.0 69.7 78.0"),
],
    model="BERT-base",
    split="dev",
    notes="‡ uses a full-precision teacher without multi-distillation. Asterisks are retained as printed.")

table(8, "Table 3", [
    {"metric":"Exact match"},
    {"metric":"F1"},
], [
    ({"method":"BERTbase","format":"E-W-A 32-32-32","weight_bits":"32","activation_bits":"32"}, "82.6 89.7"),
    ({"method":"BinaryBERT","format":"E-W-A 1-1-4","weight_bits":"1","activation_bits":"4"}, "77.9 85.8"),
    ({"method":"BinaryBERT","format":"E-W-A 1-1-2","weight_bits":"1","activation_bits":"2"}, "72.3 81.8"),
    ({"method":"BinaryBERT","format":"E-W-A 1-1-1","weight_bits":"1","activation_bits":"1"}, "1.5 8.2"),
    ({"method":"BiBERT","format":"E-W-A 1-1-1","weight_bits":"1","activation_bits":"1"}, "8.5 18.9"),
    ({"method":"BiT","format":"E-W-A 1-1-1","weight_bits":"1","activation_bits":"1"}, "63.1 74.9"),
],
    model="BERT-base",
    benchmark="SQuAD",
    benchmark_version="v1.1",
    split="dev",
    direction="higher")

coverage("Tables 1 and 3 include all GLUE and SQuAD method comparisons. The component ablation and appendix results are omitted.")
