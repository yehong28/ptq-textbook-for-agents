# 2012.15701  BinaryBERT: Pushing the Limit of BERT Quantization

table(6, "Table 1", [
    {"benchmark":"MNLI-m","metric":"Accuracy","direction":"higher"},
    {"benchmark":"MNLI-mm","metric":"Accuracy","direction":"higher"},
    {"benchmark":"QQP","metric":"Accuracy","direction":"higher"},
    {"benchmark":"QNLI","metric":"Accuracy","direction":"higher"},
    {"benchmark":"SST-2","metric":"Accuracy","direction":"higher"},
    {"benchmark":"CoLA","metric":"Matthews correlation","direction":"higher"},
    {"benchmark":"STS-B","metric":"Spearman correlation","direction":"higher"},
    {"benchmark":"MRPC","metric":"Accuracy","direction":"higher"},
    {"benchmark":"RTE","metric":"Accuracy","direction":"higher"},
    {"benchmark":"GLUE","metric":"Average score","direction":"higher"},
], [
    ({"method":"Full precision"}, "84.9 85.5 91.4 92.1 93.2 59.7 90.1 86.3 72.2 83.9"),
    ({"method":"BWN","format":"W-E-A 1-1-8","weight_bits":"1","activation_bits":"8","training":"Without data augmentation"}, "84.2 84.0 91.1 90.7 92.3 46.7 86.8 82.6 68.6 80.8"),
    ({"method":"TWS","format":"W-E-A 1-1-8","weight_bits":"1","activation_bits":"8","training":"Without data augmentation"}, "84.2 84.7 91.2 91.5 92.6 53.4 88.6 85.5 72.2 82.7"),
    ({"method":"BWN","format":"W-E-A 1-1-4","weight_bits":"1","activation_bits":"4","training":"Without data augmentation"}, "83.5 83.4 90.9 90.7 92.3 34.8 84.9 79.9 65.3 78.4"),
    ({"method":"TWS","format":"W-E-A 1-1-4","weight_bits":"1","activation_bits":"4","training":"Without data augmentation"}, "83.9 84.2 91.2 90.9 92.3 44.4 87.2 83.3 65.3 79.9"),
    ({"method":"BWN","format":"W-E-A 1-1-8","weight_bits":"1","activation_bits":"8","training":"With data augmentation"}, "84.2 84.0 91.1 91.2 92.7 54.2 88.2 86.8 70.0 82.5"),
    ({"method":"TWS","format":"W-E-A 1-1-8","weight_bits":"1","activation_bits":"8","training":"With data augmentation"}, "84.2 84.7 91.2 91.6 93.2 55.5 89.2 86.0 74.0 83.3"),
    ({"method":"BWN","format":"W-E-A 1-1-4","weight_bits":"1","activation_bits":"4","training":"With data augmentation"}, "83.5 83.4 90.9 91.2 92.5 51.9 87.7 85.5 70.4 81.9"),
    ({"method":"TWS","format":"W-E-A 1-1-4","weight_bits":"1","activation_bits":"4","training":"With data augmentation"}, "83.9 84.2 91.2 91.4 93.7 53.3 88.6 86.0 71.5 82.6"),
],
    model="BERT-base",
    split="development")

table(6, "Table 2", [
    {"benchmark":"MNLI-m","metric":"Accuracy","direction":"higher"},
    {"benchmark":"MNLI-mm","metric":"Accuracy","direction":"higher"},
    {"benchmark":"QQP","metric":"Reported score","direction":"higher"},
    {"benchmark":"QNLI","metric":"Accuracy","direction":"higher"},
    {"benchmark":"SST-2","metric":"Accuracy","direction":"higher"},
    {"benchmark":"CoLA","metric":"Reported score","direction":"higher"},
    {"benchmark":"STS-B","metric":"Reported score","direction":"higher"},
    {"benchmark":"MRPC","metric":"Reported score","direction":"higher"},
    {"benchmark":"RTE","metric":"Accuracy","direction":"higher"},
    {"benchmark":"GLUE","metric":"Average score","direction":"higher"},
], [
    ({"method":"Full precision"}, "84.5 84.1 89.5 91.3 93.0 54.9 84.4 87.9 69.9 82.2"),
    ({"method":"BWN","format":"W-E-A 1-1-8","weight_bits":"1","activation_bits":"8","training":"Without data augmentation"}, "83.3 83.4 88.9 90.1 92.3 38.1 81.2 86.1 63.1 78.5"),
    ({"method":"TWS","format":"W-E-A 1-1-8","weight_bits":"1","activation_bits":"8","training":"Without data augmentation"}, "84.1 83.6 89.0 90.0 93.1 50.5 83.4 86.0 65.8 80.6"),
    ({"method":"BWN","format":"W-E-A 1-1-4","weight_bits":"1","activation_bits":"4","training":"Without data augmentation"}, "83.5 82.5 89.0 89.4 92.3 26.7 78.9 84.2 59.9 76.3"),
    ({"method":"TWS","format":"W-E-A 1-1-4","weight_bits":"1","activation_bits":"4","training":"Without data augmentation"}, "83.6 82.9 89.0 89.3 93.1 37.4 82.5 85.9 62.7 78.5"),
    ({"method":"BWN","format":"W-E-A 1-1-8","weight_bits":"1","activation_bits":"8","training":"With data augmentation"}, "83.3 83.4 88.9 90.3 91.3 48.4 83.2 86.3 66.1 80.1"),
    ({"method":"TWS","format":"W-E-A 1-1-8","weight_bits":"1","activation_bits":"8","training":"With data augmentation"}, "84.1 83.5 89.0 89.8 91.9 51.6 82.3 85.9 67.3 80.6"),
    ({"method":"BWN","format":"W-E-A 1-1-4","weight_bits":"1","activation_bits":"4","training":"With data augmentation"}, "83.5 82.5 89.0 89.9 92.0 45.0 81.9 85.2 64.1 79.2"),
    ({"method":"TWS","format":"W-E-A 1-1-4","weight_bits":"1","activation_bits":"4","training":"With data augmentation"}, "83.6 82.9 89.0 89.7 93.1 47.9 82.9 86.6 65.8 80.2"),
],
    model="BERT-base",
    split="test",
    evaluator="GLUE evaluation server")

table(7, "Table 3", [
    {"benchmark":"SQuAD v1.1","metric":"EM","direction":"higher"},
    {"benchmark":"SQuAD v1.1","metric":"F1","direction":"higher"},
    {"benchmark":"SQuAD v2.0","metric":"EM","direction":"higher"},
    {"benchmark":"SQuAD v2.0","metric":"F1","direction":"higher"},
], [
    ({"method":"Full precision"}, "82.6 89.7 75.1 77.5"),
    ({"method":"BWN","format":"W-E-A 1-1-8","weight_bits":"1","activation_bits":"8"}, "79.2 86.9 73.6 76.6"),
    ({"method":"TWS","format":"W-E-A 1-1-8","weight_bits":"1","activation_bits":"8"}, "80.8 88.3 73.6 76.5"),
    ({"method":"BWN","format":"W-E-A 1-1-4","weight_bits":"1","activation_bits":"4"}, "77.5 85.8 71.9 75.1"),
    ({"method":"TWS","format":"W-E-A 1-1-4","weight_bits":"1","activation_bits":"4"}, "79.3 87.2 72.5 75.4"),
],
    model="BERT-base",
    split="development")

coverage("Tables 1–3 include all GLUE development and test scores and SQuAD development EM/F1. The other-model survey, FLOPs, sizes and ablations are excluded.")
