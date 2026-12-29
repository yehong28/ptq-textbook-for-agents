models=["Switch Transformer (8 experts)","Switch Transformer (16 experts)","LLaMa MoE","DeepSeek MoE"]
tasks=["GSM8K","Truthful QA","Winogrande","Hellaswag","MMLU","PIQA"]
table(9,"Table 3",[dict(benchmark=t) for t in tasks],[
    (dict(method=method,model=models[i]),v)
    for i,block in enumerate([('1.9709 1.4956 1.5261 1.4182 1.5405 1.5770', '1.3937 1.3494 1.2146 1.3623 1.2962 1.2756'),
 ('1.4352 2.0121 2.0063 1.9681 1.9964 2.0355', '1.2864 1.6856 1.5394 1.7369 1.7067 1.6080'),
 ('1.3565 1.2946 1.3925 1.3047 1.3289 1.2943', '1.1963 1.2025 1.2791 1.2258 1.1964 1.2366'),
 ('4.8182 2.9672 3.1386 3.0387 3.7359 4.0780', '3.9725 2.1749 2.4475 2.6403 2.8222 3.0585')]) for method,v in zip(["Raw","R&Q"],block)
],metric="Load Imbalance",direction="lower")
table(9,"Table 3",[dict(benchmark=t,shots={"Hellaswag":"10","GSM8K":"5","MMLU":"5"}.get(t)) for t in tasks],[
    (dict(method="Raw" if i<4 else "R&Q",model=models[i%4]),[v if v is not None else chr(92) for v in values])
    for i,values in enumerate([[None, '0.3692 ± 0.0111', '0.4964 ± 0.0141', '0.2746 ± 0.0045', '0.2295 ± 0.0035', '0.5811 ± 0.0115'],
 [None, '0.3738 ± 0.0112', '0.4901 ± 0.014', '0.2857 ± 0.0045', '0.2295 ± 0.0035', '0.5457 ± 0.0116'],
 ['0.0349 ± 0.0051', '0.2726 ± 0.0098', '0.6732 ± 0.0132', '0.5414 ± 0.0050', '0.2797 ± 0.0038', '0.7704 ± 0.0098'],
 ['0.1562 ± 0.01', '0.3109 ± 0.0103', '0.7001 ± 0.0129', '0.5984 ± 0.0049', '0.4472 ± 0.0041', '0.7884 ± 0.0095'],
 [None, '0.3640 ± 0.011', '0.4917 ± 0.0141', '0.2763 ± 0.0045', '0.2522 ± 0.0037', '0.5832 ± 0.0115'],
 [None, '0.3694 ± 0.0112', '0.4854 ± 0.014', '0.2872 ± 0.0045', '0.2495 ± 0.0036', '0.5501 ± 0.0116'],
 ['0.0364 ± 0.0052', '0.2730 ± 0.0098', '0.6669 ± 0.0132', '0.5403 ± 0.0050', '0.2797 ± 0.0038', '0.7704 ± 0.0098'],
 ['0.1539 ± 0.0099', '0.3105 ± 0.0103', '0.7064 ± 0.0128', '0.5975 ± 0.0049', '0.4467 ± 0.0041', '0.7905 ± 0.0095']])
],metric="Accuracy",direction="higher",evaluator="lm-eval-harness",
   notes="Uncertainties retained. The GSM8K cells for Switch contain a backslash. The header says Accuracy. The text also mentions generation F1 for fine-tuned Switch.")
coverage("Table 3 on p. 9, imbalance and accuracy with p. 8 protocol. Earlier router experiments and plots remain untranscribed.")
