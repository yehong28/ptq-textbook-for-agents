# AlphaTuning. Retain the separately stored task adapter and total deployment size.
def recipe(i):
    m,b=[("Fine-Tuning",None),("PTQ(WFT)","3"),("LoRA",None),("PTQ(W)+WLoRA","3"),("PTQ(W+WLoRA)","3"),
         ("AlphaTuning","3"),("AlphaTuning","2"),("AlphaTuning","1")][i if i<7 else i-7]
    return dict(model="GPT-2 Medium" if i<7 else "GPT-2 Large",method=m,weight_bits=b,format="BCQ" if m=="AlphaTuning" else None)
valid=dict(split="validation",metric="loss",direction="lower")
web=[valid]+[dict(split="test "+s,metric="BLEU",direction="higher") for s in ["unseen","seen","all"]]
columns=[dict(metric="checkpoint size",unit="MB",direction="lower"),dict(metric="total size",unit="MB",direction="lower")]+web
table(5,"Table 2",columns,[(recipe(i),ckpt+" "+total+" "+s) for i,(ckpt,total,s) in enumerate([('1420', '1420', '0.79 32.7±.6 62.0±.4 48.4±.3'),
 ('327', '327', '2.03 25.0±2.5 58.7±1.0 43.2±3.3'),
 ('1.4', '1420', '0.81 45.5±.4 64.3±.2 55.8±.3'),
 ('1.4', '328', '2.98 15.8±3.0 15.8±3.4 15.8±3.2'),
 ('327', '327', '3.36 12.6±4.1 16.6±6.7 13.6±7.5'),
 ('0.9', '327', '0.81 40.9±.5 63.2±.5 53.1±.4'),
 ('0.9', '289', '0.84 37.3±.5 62.6±.5 51.3±.5'),
 ('3096', '3096', '0.81 23.8±.3 60.8±.1 43.0±.3'),
 ('535', '535', '1.90 23.2±.8 62.7±.2 43.7±.7'),
 ('3.1', '3096', '0.79 48.4±.3 64.0±.3 57.0±.1'),
 ('3.1', '538', '1.97 20.1±5.2 27.8±4.1 24.1±4.5'),
 ('535', '535', '1.97 14.0±7.2 26.6±11.5 25.8±13.0'),
 ('1.7', '535', '0.84 47.0±.6 62.2±.2 55.3±.3'),
 ('1.7', '445', '0.82 42.7±.4 62.9±.4 53.8±.1'),
 ('1.7', '355', '0.87 28.1±.3 62.3±.7 47.1±.4')])],
      benchmark="WebNLG",notes="Printed BLEU uncertainty is a 95% confidence interval.")
trials=["train all three alpha coefficients","dropout 0.1","alternating PTQ","500 warm-up steps","3 epochs","10 epochs","base"]
base=dict(model="GPT-2 Medium",method="AlphaTuning",weight_bits="3",format="BCQ",benchmark="WebNLG")
table(6,"Table 3",web,[(dict(training=t),v) for t,v in zip(trials,['0.76 40.6±.4 63.2±.2 53.1±.1',
 '0.0 0.1 0.81 42.4±.3',
 '0.80 41.0±.6 63.0±.3 53.0±.3',
 '0.81 41.0±.2 63.3±.1 53.3±.1',
 '0.82 42.2±.6 62.9±.4 53.6±.4',
 '0.82 38.5±.7 62.7±.5 51.9±.4',
 '0.81 40.9±.5 63.2±.5 53.1±.4'])],protocol="Five trials",**base)
table(6,"Table 4",web,[(dict(group_size=g),v) for g,v in [('64', '0.78 42.7±.3 64.2±.2 54.5±.2'),
 ('256', '0.77 41.7±.4 63.9±.3 54.0±.2'),
 ('512', '0.77 41.2±.7 63.7±.1 53.7±.3'),
 ('1K', '0.79 40.9±.6 63.6±.5 53.4±.3'),
 ('hin', '0.81 40.9±.5 63.2±.5 53.1±.4'),
 ('2K', '0.84 40.9±.4 62.5±.7 52.8±.4')]],notes="hin denotes row-wise quantization.",**base)
def tasks(names):
    return [valid]+[dict(split="test",metric=s,direction="lower" if s=="TER" else "higher") for s in names.split()]
table(7,"Table 5",tasks("BLEU METEOR TER"),[(recipe(i),v) for i,v in zip([0,2,5,6,7,9,12,13],['- 46.0±0.1 0.39 0.46',
 '- 47.1±0.2 0.39 0.46',
 '1.13 46.6±0.2 0.38 0.48',
 '1.17 45.7±0.2 0.38 0.49',
 '- 46.5±0.1 0.39 0.45',
 '- 47.5±0.2 0.38 0.45',
 '1.08 47.8±0.2 0.39 0.47',
 '1.10 47.2±0.2 0.38 0.47'])],benchmark="DART")
table(8,"Table 6",tasks("BLEU NIST METEOR ROUGE_L CIDEr"),[(recipe(i),v) for i,v in zip([*range(12),13,14],['1.28 67.5±.2 8.60±.02 46.4±.2 70.8±.2 2.40±.01',
 '1.19 67.5±.5 8.58±.04 46.3±.5 70.3±.1 2.39±.01',
 '1.16 70.2±.2 8.80±.04 46.8±.1 71.7±.4 2.53±.01',
 '4.10 11.1±5.3 2.35±1.04 12.4±4.2 29.9±7.8 0.35±.18',
 '4.38 7.5±3.2 1.31±.21 11.4±.8 29.8±3.0 0.29±.04',
 '1.18 69.9±.3 8.79±.05 46.7±.2 71.7±.3 2.51±.01',
 '1.20 70.0±.4 8.80±.05 46.7±.1 71.6±.5 2.51±.01',
 '1.31 67.2±.3 8.61±.05 46.3±.1 70.5±.3 2.37±.01',
 '0.98 66.5±1.0 8.45±.10 45.7±.3 70.3±.5 2.37±.03',
 '1.13 69.8±.2 8.80±.03 46.6±.1 71.7±.1 2.51±.01',
 '1.87 50.9±3.4 6.63±.32 38.7±1.9 60.6±1.9 1.30±.19',
 '1.76 53.7±3.1 7.12±.37 40.0±1.5 61.7±1.1 1.5±.11',
 '1.14 69.7±.6 8.78±.08 46.6±.2 71.5±.3 2.51±.03',
 '1.18 69.7±.3 8.79±.03 46.6±.1 71.6±.2 2.51±.02'])],benchmark="E2E")
mnli=dict(benchmark="MNLI",split="validation")
sam=dict(benchmark="SAMSum",split="test")
size=dict(metric="weight size",direction="lower",unit="GB")
cols=[dict(size,**mnli),dict(mnli,metric="accuracy",direction="higher",unit="%"),dict(size,**sam)]
cols.extend(dict(sam,metric=m,direction="higher") for m in ["R1","R2","RL"])
table(8,"Table 7",cols,[(dict(method="Fine-Tuning"),"5.26 83.6 5.26 49.4 25.3 40.5"),(dict(method="PTQ(WFT)",weight_bits="4",group_size="h"),"1.04 76.7 1.04 13.0 5.5 11.4")]+
      [(dict(method="AlphaTuning",weight_bits=b,group_size=g),v) for b,g,v in [("4","0.5h","1.05 82.7 1.05 47.5 24.1 38.9"),("4","h","1.04 82.3 1.04 47.3 23.2 38.4"),
       ("3","0.5h","0.90 82.4 0.90 47.4 24.2 39.0"),("3","h","0.89 82.4 0.89 46.5 22.8 37.8")]],model="OPT 1.3B")
coverage("Main-text task scores in Tables 2–7 including group and training ablations. Checkpoint and total sizes in Table 2 and weight sizes in Table 7. Trainable parameter counts and figures are not exhaustive.")
