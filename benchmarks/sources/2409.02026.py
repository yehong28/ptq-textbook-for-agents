# 2409.02026  Preprint

table(8, "Table 1", [
    {"model":"OPT-125M"},
    {"model":"OPT-350M"},
    {"model":"OPT-1.3B"},
    {"model":"OPT-2.7B"},
    {"model":"OPT-6.7B"},
    {"model":"OPT-13B"},
    {"model":"OPT-30B"},
    {"model":"OPT-66B"},
    {"model":"Llama 2 7B"},
    {"model":"Llama 2 13B"},
    {"model":"Llama 2 70B"},
], [
    ({"method":"Full precision (FP16)"}, "27.65 22.00 14.63 12.47 10.86 10.13 9.56 9.34 5.47 4.88 3.32"),
    ({"method":"RTN","effective_bits":"4"}, "37.28 25.94 48.17 16.92 12.10 11.32 10.98 111.36 5.73 4.98 3.46"),
    ({"method":"GPTQ","effective_bits":"4"}, "32.05 23.87 15.47 12.83 11.14 10.29 9.57 9.34 5.69 4.98 3.42"),
    ({"method":"GPTQ/256","effective_bits":"4"}, "30.53 23.83 14.91 12.52 11.02 10.22 9.60 9.46 5.69 5.02 3.44"),
    ({"method":"OWQ (4.01 bits)","effective_bits":"4.01"}, "29.47 23.19 15.01 12.39 10.87 10.26 9.50 9.25 5.63 5.01 3.43"),
    ({"method":"AWQ","effective_bits":"4"}, "29.11 – 14.95 12.74 10.93 10.22 9.59 9.39 5.60 4.97 3.41"),
    ({"method":"CVXQ (Ours)","effective_bits":"4"}, "27.90 22.89 14.20 12.12 10.52 10.08 9.45 9.21 5.57 4.97 3.40"),
    ({"method":"RTN","effective_bits":"3"}, "1284.92 64.57 119.47 298.00 23.54 46.04 18.80 6122.33 6.66 5.52 3.98"),
    ({"method":"GPTQ","effective_bits":"3"}, "53.43 32.28 20.90 16.55 12.88 11.58 10.29 9.90 6.43 5.48 3.88"),
    ({"method":"GPTQ/256","effective_bits":"3"}, "41.22 29.96 16.98 13.94 11.39 10.41 9.81 11.13 6.75 5.59 4.00"),
    ({"method":"OWQ (3.01 bits)","effective_bits":"3.01"}, "35.26 26.59 16.40 13.21 11.21 11.48 9.59 9.28 6.21 5.36 3.77"),
    ({"method":"AWQ","effective_bits":"3"}, "36.77 – 16.32 13.54 11.41 10.67 9.85 9.63 6.24 5.32 3.74"),
    ({"method":"CVXQ (Ours)","effective_bits":"3"}, "30.71 25.96 14.75 12.42 11.07 10.28 9.56 9.29 6.00 5.26 3.74"),
],
    benchmark="WikiText2",
    metric="Perplexity",
    direction="lower")

table(9, "Table 4", [
    {"model":"Llama 2 7B"},
    {"model":"Llama 2 13B"},
    {"model":"Llama 2 70B"},
], [
    ({"method":"FP16"}, "14.10 23.43 53.90"),
],
    benchmark="GSM8K",
    metric="Accuracy",
    unit="%",
    direction="higher")

table(9, "Table 4", [
    {"weight_bits":"4","model":"Llama 2 7B"},
    {"weight_bits":"4","model":"Llama 2 13B"},
    {"weight_bits":"4","model":"Llama 2 70B"},
    {"weight_bits":"3","model":"Llama 2 7B"},
    {"weight_bits":"3","model":"Llama 2 13B"},
    {"weight_bits":"3","model":"Llama 2 70B"},
], [
    ({"method":"RTN"}, "7.05 19.11 46.93 1.82 1.67 6.14"),
    ({"method":"GPTQ/256"}, "11.60 21.46 52.01 6.60 14.48 46.47"),
    ({"method":"AWQ/256"}, "14.33 23.12 50.34 6.97 16.76 48.07"),
    ({"method":"CVXQ/256"}, "12.74 23.05 53.37 8.87 18.04 48.60"),
],
    benchmark="GSM8K",
    metric="Accuracy",
    unit="%",
    direction="higher")

table(9, "Table 4", [
    {"benchmark":"WikiText2","metric":"Perplexity","direction":"lower"},
], [
    ({"method":"FP16"}, "5.47"),
    ({"method":"OWQ","effective_bits":"2.1"}, "39.56"),
    ({"method":"OWQ","effective_bits":"2.2"}, "11.25"),
    ({"method":"OWQ","effective_bits":"2.4"}, "10.79"),
    ({"method":"OWQ","effective_bits":"2.6"}, "10.43"),
    ({"method":"OWQ","effective_bits":"2.8"}, "10.24"),
    ({"method":"OWQ/256","effective_bits":"2.1"}, "10.34"),
    ({"method":"OWQ/256","effective_bits":"2.2"}, "10.01"),
    ({"method":"OWQ/256","effective_bits":"2.4"}, "9.98"),
    ({"method":"OWQ/256","effective_bits":"2.6"}, "9.50"),
    ({"method":"OWQ/256","effective_bits":"2.8"}, "9.26"),
    ({"method":"OWQ/128","effective_bits":"2.1"}, "10.01"),
    ({"method":"OWQ/128","effective_bits":"2.2"}, "9.66"),
    ({"method":"OWQ/128","effective_bits":"2.4"}, "9.42"),
    ({"method":"OWQ/128","effective_bits":"2.6"}, "9.38"),
    ({"method":"OWQ/128","effective_bits":"2.8"}, "9.14"),
    ({"method":"CVXQ/256","effective_bits":"2.1"}, "9.47"),
    ({"method":"CVXQ/256","effective_bits":"2.2"}, "8.39"),
    ({"method":"CVXQ/256","effective_bits":"2.4"}, "7.05"),
    ({"method":"CVXQ/256","effective_bits":"2.6"}, "6.56"),
    ({"method":"CVXQ/256","effective_bits":"2.8"}, "6.21"),
],
    model="Llama 2 7B")

coverage("Tables 1 and 4 include all perplexities and GSM8K scores. Identical repeated FP16 cells in Table 4 appear once. Sensitivity and pruning panels are excluded.")
