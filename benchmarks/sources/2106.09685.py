# LoRA adaptation comparisons. No weight precision is assigned.
def parse(items):
    models={"RoBbase":"RoBERTa base","RoBlarge":"RoBERTa large","DeBXXL":"DeBERTa XXL","GPT-2 M":"GPT-2 Medium","GPT-2 L":"GPT-2 Large"}
    for name,method,mark,params,values in items:
        note={"*":"Quoted from prior work.","†":"Setup similar to Houlsby et al. (2019).","":"Authors' reported runs."}[mark]
        yield dict(method=method,model=models[name],training=params+" trainable parameters",notes="Adaptation comparator. "+note),values
cols=[dict(benchmark="GLUE "+b,metric={"MNLI":"overall matched and mismatched accuracy","CoLA":"Matthews correlation","STS-B":"Pearson correlation","Avg.":"average"}.get(b,"accuracy")) for b in "MNLI SST-2 MRPC CoLA QNLI QQP RTE STS-B Avg.".split()]
table(6,"Table 2",cols,list(parse([('RoBbase', 'FT', '*', '125.0M', '87.6 94.8 90.2 63.6 92.8 91.9 78.7 91.2 86.4'),
 ('RoBbase', 'BitFit', '*', '0.1M', '84.7 93.7 92.7 62.0 91.8 84.0 81.5 90.8 85.2'),
 ('RoBbase', 'AdptD', '*', '0.3M', '87.1±.0 94.2±.1 88.5±1.1 60.8±.4 93.1±.1 90.2±.0 71.5±2.7 89.7±.3 84.4'),
 ('RoBbase', 'AdptD', '*', '0.9M', '87.3±.1 94.7±.3 88.4±.1 62.6±.9 93.0±.2 90.6±.0 75.9±2.2 90.3±.1 85.4'),
 ('RoBbase', 'LoRA', '', '0.3M', '87.5±.3 95.1±.2 89.7±.7 63.4±1.2 93.3±.3 90.8±.1 86.6±.7 91.5±.2 87.2'),
 ('RoBlarge', 'FT', '*', '355.0M', '90.2 96.4 90.9 68.0 94.7 92.2 86.6 92.4 88.9'),
 ('RoBlarge', 'LoRA', '', '0.8M', '90.6±.2 96.2±.5 90.9±1.2 68.2±1.9 94.9±.3 91.6±.1 87.4±2.5 92.6±.2 89.0'),
 ('RoBlarge', 'AdptP', '†', '3.0M', '90.2±.3 96.1±.3 90.2±.7 68.3±1.0 94.8±.2 91.9±.1 83.8±2.9 92.1±.7 88.4'),
 ('RoBlarge', 'AdptP', '†', '0.8M', '90.5±.3 96.6±.2 89.7±1.2 67.8±2.5 94.8±.3 91.7±.2 80.1±2.9 91.9±.4 87.9'),
 ('RoBlarge', 'AdptH', '†', '6.0M', '89.9±.5 96.2±.3 88.7±2.9 66.5±4.4 94.7±.2 92.1±.1 83.4±1.1 91.0±1.7 87.8'),
 ('RoBlarge', 'AdptH', '†', '0.8M', '90.3±.3 96.3±.5 87.7±1.7 66.3±2.0 94.7±.2 91.5±.1 72.9±2.9 91.5±.5 86.4'),
 ('RoBlarge', 'LoRA', '†', '0.8M', '90.6±.2 96.2±.5 90.2±1.0 68.2±1.9 94.8±.3 91.6±.2 85.2±1.1 92.3±.5 88.6'),
 ('DeBXXL', 'FT', '*', '1500.0M', '91.8 97.2 92.0 72.0 96.0 92.7 93.9 92.9 91.1'),
 ('DeBXXL', 'LoRA', '', '4.7M', '91.9±.2 96.9±.2 92.6±.6 72.4±1.1 96.0±.1 92.9±.1 94.9±.4 93.0±.2 91.3')])),direction="higher")
table(7,"Table 3",[dict(metric=m) for m in ["BLEU","NIST","MET","ROUGE-L","CIDEr"]],list(parse([('GPT-2 M', 'FT', '*', '354.92M', '68.2 8.62 46.2 71.0 2.47'),
 ('GPT-2 M', 'AdapterL', '*', '0.37M', '66.3 8.41 45.0 69.8 2.40'),
 ('GPT-2 M', 'AdapterL', '*', '11.09M', '68.9 8.71 46.1 71.3 2.47'),
 ('GPT-2 M', 'AdapterH', '', '11.09M', '67.3±.6 8.50±.07 46.0±.2 70.7±.2 2.44±.01'),
 ('GPT-2 M', 'FTTop2', '*', '25.19M', '68.1 8.59 46.0 70.8 2.41'),
 ('GPT-2 M', 'PreLayer', '*', '0.35M', '69.7 8.81 46.1 71.4 2.49'),
 ('GPT-2 M', 'LoRA', '', '0.35M', '70.4±.1 8.85±.02 46.8±.2 71.8±.1 2.53±.02'),
 ('GPT-2 L', 'FT', '*', '774.03M', '68.5 8.78 46.0 69.9 2.45'),
 ('GPT-2 L', 'AdapterL', '', '0.88M', '69.1±.1 8.68±.03 46.3±.0 71.4±.2 2.49±.0'),
 ('GPT-2 L', 'AdapterL', '', '23.00M', '68.9±.3 8.70±.04 46.1±.1 71.3±.2 2.45±.02'),
 ('GPT-2 L', 'PreLayer', '*', '0.77M', '70.3 8.85 46.2 71.7 2.47'),
 ('GPT-2 L', 'LoRA', '', '0.77M', '70.4±.1 8.89±.02 46.8±.2 72.0±.2 2.47±.02')])),benchmark="E2E NLG Challenge",direction="higher")
coverage("Adaptation comparators from Tables 2 and 3. Includes printed uncertainty and separate parameter counts. GPT-3 results and later ablations excluded.")
