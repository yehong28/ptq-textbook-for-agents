# any4: Learned 4-bit Numeric Representation for LLMs
formats = [dict(benchmark=b,metric="perplexity",direction="lower") for b in ["WikiText-2","C4","PTB","CodeParrot"]]
tasks = [dict(benchmark=b,metric="Pass@1",unit="%",direction="higher") for b in ["HumanEval","MBPP"]]
tasks += [dict(benchmark=b,metric="accuracy",unit="%",direction="higher") for b in ["MMLU","HellaSwag","GSM8K","BBH"]]
def config(model,fmt):
    row = dict(model=model,method=fmt,format=fmt)
    if fmt=="FP16":
        row.update(weight_bits="16")
    else:
        row.update(weight_bits="4", group_size="128",protocol="Symmetric scaling" if model=="Llama3 70B" else "Asymmetric scaling")
    return row
table(7, "Table 1", formats+tasks, [
    (config("BBH","FP16"), "9.76 12.77 16.56 3.49 16.46 21.4 36.1 47.7 6.60 31.1"),
    (config("BBH","INT4"), "11.89 15.74 20.32 4.08 9.76 11.4 30.1 44.7 3.18 26.2"),
    (config("BBH","FP4"), "13.01 17.11 21.89 4.28 8.54 5.8 29.3 43.6 2.27 23.3"),
    (config("BBH","NF4"), "10.99 14.63 18.78 3.82 13.4 13.8 33.3 45.8 2.65 26.8"),
    (config("BBH","ANY4"), "10.63 13.95 17.94 3.71 11.0 18.6 32.9 46.7 3.71 29.0"),
    (config("Llama3 8B","FP16"), "6.14 8.93 10.59 2.54 29.3 41.4 62.0 60.1 50.7 62.8"),
    (config("Llama3 8B","INT4"), "6.87 9.89 11.37 2.83 23.2 35.4 59.6 58.6 40.6 58.5"),
    (config("Llama3 8B","FP4"), "7.10 10.22 11.81 2.89 22.0 36.8 57.1 58.5 35.0 53.2"),
    (config("Llama3 8B","NF4"), "6.63 9.52 11.14 2.72 23.2 39.2 60.7 59.1 41.1 59.0"),
    (config("Llama3 8B","ANY4"), "6.51 9.40 11.07 2.68 21.3 39.2 61.0 59.5 41.7 59.2"),
    (config("Llama3 70B","FP16"), "2.86 6.77 8.16 1.91 17.7 60.8 75.4 66.3 80.6 82.4"),
    (config("Llama3 70B","INT4"), "3.63 7.97 8.86 2.21 18.3 45.0 73.0 66.2 73.9 78.4"),
    (config("Llama3 70B","FP4"), "3.94 7.76 8.99 2.17 22.0 50.8 71.9 65.6 75.3 77.9"),
    (config("Llama3 70B","NF4"), "3.43 7.67 8.84 2.15 18.9 39.6 73.7 66.1 75.9 79.3"),
    (config("Llama3 70B","ANY4"), "3.20 7.01 8.33 1.99 17.1 57.4 75.1 66.1 78.5 81.8"),
])
wiki = dict(benchmark="WikiText-2",metric="perplexity",direction="lower")
table(8, "Table 2", [dict(model="Llama3 "+size) for size in ["8B","70B"]], [
    (dict(method="FP16",weight_bits="16"), "6.1 2.9"),
    (dict(method="RTN", weight_bits="4", format="INT4"), "6.9 3.6"),
    (dict(method="RTN", weight_bits="3", format="INT3"), "17.1 11.8"),
    (dict(method="RTN", weight_bits="2", format="INT2"), "1.9E3 4.6E5"),
    (dict(method="GPTQ", weight_bits="4", format="INT4", notes="Reported from Huang et al. (2024)"), "6.5 3.3"),
    (dict(method="GPTQ", weight_bits="3", format="INT3", notes="Reported from Huang et al. (2024)"), "8.2 5.2"),
    (dict(method="GPTQ", weight_bits="2", format="INT2", notes="Reported from Huang et al. (2024)"), "2.1E2 11.9"),
    (dict(method="AWQ", weight_bits="4", format="INT4", notes="Reported from Huang et al. (2024)"), "6.6 3.3"),
    (dict(method="AWQ", weight_bits="3", format="INT3", notes="Reported from Huang et al. (2024)"), "8.2 4.8"),
    (dict(method="AWQ", weight_bits="2", format="INT2", notes="Reported from Huang et al. (2024)"), "1.7E6 1.7E6"),
    (dict(method="QuIP", weight_bits="4", format="INT4", notes="Reported from Huang et al. (2024)"), "6.5 3.4"),
    (dict(method="QuIP", weight_bits="3", format="INT3", notes="Reported from Huang et al. (2024)"), "7.5 4.7"),
    (dict(method="QuIP", weight_bits="2", format="INT2", notes="Reported from Huang et al. (2024)"), "85.1 13.0"),
    (dict(method="RTN", weight_bits="4", format="ANY4"), "6.5 3.2"),
    (dict(method="RTN", weight_bits="3", format="ANY3"), "8.0 4.6"),
    (dict(method="RTN", weight_bits="2", format="ANY2"), "1.0E3 253.8"),
], **wiki)
small = "Llama3.2 1B"
table(9, "Table 3", formats, [
    (dict(method="FP16",weight_bits="16"), "9.76 12.77 16.56 3.49"),
    (dict(method="ANY4",weight_bits="4",calibration="WikiText-2, 128 samples, sequence length 2048"), "10.70 14.08 18.02 3.74"),
    (dict(method="ANY4",weight_bits="4",calibration="Pile, 128 samples, sequence length 2048"), "10.70 13.99 18.26 3.74"),
    (dict(method="ANY4",weight_bits="4",calibration="C4, 128 samples, sequence length 4096"), "10.74 14.14 18.10 3.75"),
    (dict(method="ANY4",weight_bits="4",calibration="C4, 128 samples, sequence length 2048"), "10.67 14.05 17.97 3.74"),
    (dict(method="ANY4",weight_bits="4",calibration="C4, 128 samples, sequence length 512"), "10.62 13.96 18.03 3.72"),
    (dict(method="ANY4",weight_bits="4",calibration="Handwritten Prompt, 1 sample"), "10.63 13.95 17.94 3.71"),
], model=small,protocol="Evaluation length 2048")
table(9, "Table 4", [dict(model=small)], [
    (dict(method="FP16",weight_bits="16"), "12.77"),
], benchmark="C4", metric="perplexity", direction="lower")
table(9, "Table 4", [dict(group_size=g) for g in ["64","128","256","512","1024"]], [
    (dict(method="FP4"),"16.19 17.11 18.12 20.43 2.3E6"),
    (dict(method="NF4"),"14.27 14.63 14.98 15.38 7.8E5"),
    (dict(method="ANY4"),"13.75 13.95 14.09 14.24 14.34"),
], model=small,weight_bits="4", benchmark="C4",metric="perplexity",direction="lower")
coverage("All main-body Tables 1–4. Table 2 includes the quoted Huang et al. comparisons. Table 4 prints one shared FP16 reference. Appendix models, plots and supplementary kernels excluded.")
