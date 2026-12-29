strategies=["BF16","COLLAGE-light","COLLAGE-plus","BF16 + FP32Optim + FP32MW"]
def method(m):
    return dict(method=m,format="BF16 weights and gradients",weight_bits="16")
table(6,"Table 2",[dict(metric="training memory",unit="bytes/parameter",direction="lower")],
    [(method(m),v) for m,v in zip(strategies,["8","10","12","16"])],model=None,benchmark="optimizer state and model",training="AdamW")
ppl=dict(metric="perplexity",direction="lower",benchmark="pre-training")
table(7,"Table 3",[dict(model=m,protocol="Phase "+t+", β2 = 0.999") for m in ["BERT-base","BERT-large"] for t in "12"]+[
    dict(model="RoBERTa-base",protocol="β2 = 0.98")],[(method(m),v) for m,v in zip(strategies[:3]+["BF16 + FP32Optim",strategies[3]],
    ["8.67 7.61 6.05 5.47 3.82","5.99 5.26 4.39 3.90 3.49","5.26 4.66 3.94 3.53 3.49","6.23 5.64 4.66 4.22 3.82","5.26 4.71 4.06 3.63 3.46"])],**ppl)
table(8,"Table 4",[dict(benchmark="GLUE "+b) for b in "MRPC QNLI SST-2 CoLA RTE STS-B QQP MNLI Avg".split()],
    [(dict(method(strategies[i%4]),model="BERT-base-uncased" if i<4 else "RoBERTa-base"),v) for i,v in enumerate(['0.8210 0.8832 0.8890 0.3522 0.6462 0.8666/0.8618 0.8973 0.7993 0.7796',
 '0.8431 0.8974 0.9071 0.4149 0.6606 0.8837/0.8785 0.9031 0.8184 0.8007',
 '0.8602 0.9090 0.9128 0.4314 0.6698 0.8851/0.8821 0.9069 0.8330 0.8100',
 '0.8651 0.9071 0.9036 0.4212 0.6714 0.8890/0.8849 0.9064 0.8330 0.8090',
 '0.8504 0.8914 0.9000 0.3866 0.6281 0.8636/0.8625 0.8981 0.8155 0.7884',
 '0.8455 0.9000 0.9025 0.4460 0.6281 0.8636/0.8635 0.9002 0.8182 0.7964',
 '0.8529 0.9040 0.9048 0.4588 0.6137 0.8658/0.8647 0.9005 0.8230 0.7986',
 '0.8406 0.8993 0.9002 0.3870 0.6389 0.8622/0.8631 0.8999 0.8203 0.7901'])],
    metric="reported score",direction="higher",notes="STS-B is a slash-separated pair as printed. Strategy letters mapped via Table 2.")
table(8,"Table 5",[dict(model=m,protocol="AdamW β2 = "+b,split=t) for m,b in [
    ("GPT-125M","0.95"),("GPT-1.3B","0.95"),("GPT-2.7B","0.95"),("GPT-6.7B","0.95"),("OpenLLaMA-7B","0.95"),("OpenLLaMA-7B","0.99")]
    for t in ["train","validation"]],[(method(m),v) for m,v in zip(strategies,[
    "14.73 15.64 10.28 12.43 9.97 12.18 9.87 12.18 6.36 4.81 15.96 12.55",
    "14.01 15.03 8.50 17.70 8.33 11.36 8.17 11.13 5.99 4.53 8.00 5.99",
    "14.01 15.03 8.50 17.70 8.33 11.36 8.17 11.13 5.99 4.57 6.11 4.62",
    "13.87 15.03 8.50 17.70 8.33 11.36 8.17 11.13 5.99 4.57 8.58 6.42"])],**ppl)
table(9,"Table 6",[dict(protocol="Global batch "+batch+", AdamW β2 = "+beta,split=t)
    for batch in ["1024","2048"] for beta in ["0.95","0.99","0.999"] for t in ["train","validation"]],
    [(method(m),v) for m,v in zip(strategies,[
    "14.73 15.64 14.88 15.80 17.29 18.17 14.73 15.18 14.88 15.33 17.64 15.33",
    "14.01 15.03 14.01 15.03 14.88 15.80 13.87 14.44 13.87 14.44 14.59 15.18",
    "14.01 15.03 14.01 15.03 14.15 15.18 13.87 14.44 13.87 14.44 14.01 14.59",
    "13.87 15.03 14.01 15.03 14.01 15.03 13.87 14.44 13.87 14.44 14.01 14.59"])],model="GPT-125M",**ppl)
table(9,"Table 7",[dict(model=m) for m in ["GPT-1.3B","GPT-2.7B","GPT-6.7B","OpenLlama 7B"]],
    [(method(m),v) for m,v in zip(strategies,["1.78× 2.59× 3.82× 3.15×","1.74× 2.57× 3.74× 3.14×","1.67× 2.48× 3.57× 3.05×","1× 1× 1× 1×"])],
    benchmark="pre-training",metric="speedup relative to option D",direction="higher",unit="×",hardware="1 aws.p4.24xlarge",protocol="Sequence parallel off")
table(9,"Table 8",[dict(protocol="Tensor parallel 8, pipeline parallel 2, microbatch "+b+", sequence length "+s)
    for b in "12" for s in ["1024","2048"]],[(method(m),v) for m,v in zip(strategies,["✓ ✓ ✓ ✓","✓ ✓ ✓ OOM","✓ ✓ ✓ OOM","✓ OOM OOM OOM"])],
    benchmark="pre-training",metric="fits in memory",model="GPT-NeoX-30B",hardware="2 aws.p4.24xlarge, each 8 NVIDIA A100 40GB")
table(8,"Memory passage",[dict(model="Average"),dict(model="OpenLLaMA-7B")],
    [(method(strategies[1]),"23.8% 27.8%"),(method(strategies[2]),"15.6% 18.5%")],benchmark="pre-training",metric="peak memory reduction vs D",
    direction="higher",unit="%",hardware="8 NVIDIA A100 40GB",protocol="Sequence length 2048, global batch 128, microbatch 1")
coverage("Tables 2–8 and reported memory savings. Identical GPT train and validation pairs printed under distinct options are retained. Figure curves and other prose remain to check.")
