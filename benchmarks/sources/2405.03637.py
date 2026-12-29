# 2405.03637  COLLAGE: Light-Weight Low-Precision Strategy for LLM Training

table(7, "Table 3", [
    {"model":"BERT-base","checkpoint":"Phase-1"},
    {"model":"BERT-base","checkpoint":"Phase-2"},
    {"model":"BERT-large","checkpoint":"Phase-1"},
    {"model":"BERT-large","checkpoint":"Phase-2"},
    {"model":"RoBERTa-base"},
], [
    ({"method":"A"}, "8.67 7.61 6.05 5.47 3.82"),
    ({"method":"B (COLLAGE-light)"}, "5.99 5.26 4.39 3.90 3.49"),
    ({"method":"C (COLLAGE-plus)"}, "5.26 4.66 3.94 3.53 3.49"),
    ({"method":"D−MW (BF16 + FP32Optim)"}, "6.23 5.64 4.66 4.22 3.82"),
    ({"method":"D"}, "5.26 4.71 4.06 3.63 3.46"),
],
    benchmark="Wikipedia-en",
    metric="Perplexity",
    direction="lower")

table(8, "Table 4", [
    {"benchmark":"MRPC","metric":"Reported score","direction":"higher"},
    {"benchmark":"QNLI","metric":"Reported score","direction":"higher"},
    {"benchmark":"SST-2","metric":"Reported score","direction":"higher"},
    {"benchmark":"CoLA","metric":"Reported score","direction":"higher"},
    {"benchmark":"RTE","metric":"Reported score","direction":"higher"},
    {"benchmark":"STS-B","metric":"Reported score","direction":"higher"},
    {"benchmark":"QQP","metric":"Reported score","direction":"higher"},
    {"benchmark":"MNLI","metric":"Reported score","direction":"higher"},
    {"benchmark":"GLUE","metric":"Average score","direction":"higher"},
], [
    ({"method":"A","model":"BERT-base"}, "0.8210 0.8832 0.8890 0.3522 0.6462 0.8666/0.8618 0.8973 0.7993 0.7796"),
    ({"method":"B (ours)","model":"BERT-base"}, "0.8431 0.8974 0.9071 0.4149 0.6606 0.8837/0.8785 0.9031 0.8184 0.8007"),
    ({"method":"C (ours)","model":"BERT-base"}, "0.8602 0.9090 0.9128 0.4314 0.6698 0.8851/0.8821 0.9069 0.8330 0.8100"),
    ({"method":"D","model":"BERT-base"}, "0.8651 0.9071 0.9036 0.4212 0.6714 0.8890/0.8849 0.9064 0.8330 0.8090"),
    ({"method":"A","model":"RoBERTa-base"}, "0.8504 0.8914 0.9000 0.3866 0.6281 0.8636/0.8625 0.8981 0.8155 0.7884"),
    ({"method":"B (ours)","model":"RoBERTa-base"}, "0.8455 0.9000 0.9025 0.4460 0.6281 0.8636/0.8635 0.9002 0.8182 0.7964"),
    ({"method":"C (ours)","model":"RoBERTa-base"}, "0.8529 0.9040 0.9048 0.4588 0.6137 0.8658/0.8647 0.9005 0.8230 0.7986"),
    ({"method":"D","model":"RoBERTa-base"}, "0.8406 0.8993 0.9002 0.3870 0.6389 0.8622/0.8631 0.8999 0.8203 0.7901"),
])

table(8, "Table 5", [
    {"model":"GPT-125M","split":"train"},
    {"model":"GPT-125M","split":"validation"},
    {"model":"GPT-1.3B","split":"train"},
    {"model":"GPT-1.3B","split":"validation"},
    {"model":"GPT-2.7B","split":"train"},
    {"model":"GPT-2.7B","split":"validation"},
    {"model":"GPT-6.7B","split":"train"},
    {"model":"GPT-6.7B","split":"validation"},
], [
    ({"method":"A (BF16)"}, "14.73 15.64 10.28 12.43 9.97 12.18 9.87 12.18"),
    ({"method":"B (COLLAGE-light)"}, "14.01 15.03 8.50 17.70 8.33 11.36 8.17 11.13"),
    ({"method":"C (COLLAGE-plus)"}, "14.01 15.03 8.50 17.70 8.33 11.36 8.17 11.13"),
    ({"method":"D (BF16 + FP32Optim + FP32MW)"}, "13.87 15.03 8.50 17.70 8.33 11.36 8.17 11.13"),
],
    benchmark="Wikipedia",
    metric="Perplexity",
    direction="lower",
    protocol="β2 = 0.95")

coverage("Tables 3–4 and the GPT side of Table 5 include pretraining and GLUE results. OpenLLaMA corpus labels require verification. System performance and later studies are excluded.")
