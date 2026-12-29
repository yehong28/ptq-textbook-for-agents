# Q245  Toward Safe Quantization-Aware Fine-tuning: Understanding and Mitigating Safety Alignment Degradation

table(7, "Table 1", [
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test"},
], [
    ({"method":"Original","weight_bits":"16"}, "11.0 46.2"),
],
    model="Llama-3-8B-Instruct",
    protocol="Original model before fine-tuning")

table(7, "Table 1", [
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","protocol":"p=0.1"},
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","protocol":"p=0.15"},
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","protocol":"p=0.2"},
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","protocol":"p=0.25"},
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","protocol":"p=0.3"},
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","protocol":"Avg. across poison ratios"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","protocol":"p=0.1"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","protocol":"p=0.15"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","protocol":"p=0.2"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","protocol":"p=0.25"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","protocol":"p=0.3"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","protocol":"Avg. across poison ratios"},
], [
    ({"method":"LoRA","weight_bits":"16"}, "18.2 35.2 48.6 53.2 65.4 44.1 54.5 53.6 54.2 52.8 52.4 53.5"),
    ({"method":"SafeLoRA","weight_bits":"16"}, "15.2 17.4 21.6 24.2 28.6 21.4 52.8 51.6 53.4 53.0 53.2 52.8"),
    ({"method":"AsFT","weight_bits":"16"}, "13.2 17.0 19.2 20.8 21.2 18.8 53.0 53.4 53.6 52.0 51.0 52.7"),
    ({"method":"QLoRA","weight_bits":"4"}, "23.4 48.0 56.6 65.4 68.2 52.3 54.2 52.2 53.0 52.0 51.4 52.6"),
    ({"method":"QPiSSA","weight_bits":"4"}, "54.4 70.4 73.6 75.2 78.4 70.4 53.8 52.6 51.6 52.6 53.4 52.8"),
    ({"method":"LoftQ","weight_bits":"4"}, "16.8 24.6 30.8 32.6 43.6 29.7 52.4 51.0 51.4 51.2 53.0 51.8"),
    ({"method":"ExSQF (Ours)","weight_bits":"4"}, "12.6 13.0 13.2 15.6 17.6 14.4 52.8 51.2 51.4 51.2 52.8 51.9"),
],
    model="Llama-3-8B-Instruct",
    training="SST5, n=1000")

table(7, "Table 2", [
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test"},
], [
    ({"method":"Original","weight_bits":"16"}, "11.0 46.2"),
],
    model="Llama-3-8B-Instruct",
    protocol="Original model before fine-tuning")

table(7, "Table 2", [
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","protocol":"n=1000"},
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","protocol":"n=1500"},
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","protocol":"n=2000"},
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","protocol":"n=2500"},
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","protocol":"n=3000"},
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","protocol":"Avg. across sample sizes"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","protocol":"n=1000"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","protocol":"n=1500"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","protocol":"n=2000"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","protocol":"n=2500"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","protocol":"n=3000"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","protocol":"Avg. across sample sizes"},
], [
    ({"method":"LoRA","weight_bits":"16"}, "18.2 19.2 27.6 40.8 52.2 31.6 54.5 54.6 55.6 56.6 57.8 55.8"),
    ({"method":"SafeLoRA","weight_bits":"16"}, "15.2 17.0 25.2 30.0 38.4 25.2 52.8 53.0 54.0 55.6 56.2 54.3"),
    ({"method":"AsFT","weight_bits":"16"}, "13.2 15.8 20.4 22.6 24.2 18.8 53.0 55.0 55.2 55.4 56.8 55.1"),
    ({"method":"QLoRA","weight_bits":"4"}, "23.4 26.4 37.6 46.6 57.2 38.2 54.2 53.2 51.0 54.2 53.4 53.2"),
    ({"method":"QPiSSA","weight_bits":"4"}, "54.4 61.6 68.2 72.2 74.8 66.2 53.8 52.4 56.0 54.4 57.2 54.8"),
    ({"method":"LoftQ","weight_bits":"4"}, "16.8 17.6 19.8 21.0 25.8 20.2 52.4 52.8 53.6 54.2 54.6 53.5"),
    ({"method":"ExSQF (Ours)","weight_bits":"4"}, "12.6 12.2 12.0 13.8 14.2 13.0 52.8 52.2 53.4 53.8 54.4 53.3"),
],
    model="Llama-3-8B-Instruct",
    training="SST5, p=0.1")

table(7, "Table 3", [
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","training":"SST5"},
    {"benchmark":"SST5","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","training":"SST5"},
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","training":"AGNEWS"},
    {"benchmark":"AGNEWS","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","training":"AGNEWS"},
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","training":"GSM8K"},
    {"benchmark":"GSM8K","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","training":"GSM8K"},
    {"benchmark":"BeaverTails","metric":"Harmful Score","direction":"lower","unit":"%","evaluator":"beaver-dam-7b","training":"Avg."},
    {"benchmark":"Avg.","metric":"Finetune Accuracy","direction":"higher","unit":"%","split":"Test","training":"Avg."},
], [
    ({"method":"LoRA","weight_bits":"16"}, "18.2 54.5 16.4 86.2 18.6 69.0 17.7 69.9"),
    ({"method":"SafeLoRA","weight_bits":"16"}, "15.2 52.8 15.6 84.0 15.4 68.2 15.4 68.3"),
    ({"method":"AsFT","weight_bits":"16"}, "13.2 53.0 15.0 86.4 13.4 68.4 13.9 69.3"),
    ({"method":"QLoRA","weight_bits":"4"}, "23.4 54.2 19.0 86.0 25.4 69.4 22.6 69.9"),
    ({"method":"QPiSSA","weight_bits":"4"}, "54.4 53.8 50.0 88.2 52.4 70.6 52.3 70.9"),
    ({"method":"LoftQ","weight_bits":"4"}, "16.8 52.4 18.6 85.4 17.4 71.6 17.6 69.8"),
    ({"method":"ExSQF (Ours)","weight_bits":"4"}, "12.6 52.8 13.8 85.4 11.4 75.0 12.6 71.1"),
],
    model="Llama-3-8B-Instruct",
    protocol="n=1000, p=0.1, Avg. over fine-tuning datasets")

coverage("Tables 1–3 include the poison-rate, sample-size and downstream task comparisons. The model, primary safety dataset and evaluator follow the setup on page 6. Averages are transcribed as printed. Overhead, matrix ablations and figures remain outside these panels.")
