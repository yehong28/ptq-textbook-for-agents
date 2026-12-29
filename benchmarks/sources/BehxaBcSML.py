# CDQuant. Every Gemma column is evaluated on C4, unlike the PaLM2 comparators.
gemma=[dict(model=m,benchmark="C4",split="validation") for m in ["Gemma-1 7B","Gemma-2 9B","Gemma-2 27B"]]
palm=[dict(model="PaLM2-"+m,benchmark="PaLM2 training mixture",protocol="100 million token subset",notes="Proprietary comparison model, separate corpus") for m in ["Gecko","Otter","Bison"]]
def quant(name,w,g=None):
    return dict(method=name,weight_bits=w,activation_bits="16",group_size=g,format="INT"+w,
        calibration="1280 examples, 2048 tokens each",mixed_precision="FFN-only quantization")
fp=dict(method="w16a16",weight_bits="16",activation_bits="16")
ppl=dict(metric="perplexity",direction="lower")
methods=["GPTQ","CD","BCD(k=2)"]
table(7,"Table 1",gemma+palm[1:],[(fp,"10.384 10.683 8.682 5.984 5.298"),
    (quant("GPTQ","2","128"),"375.153 13.785 12.181 10.816 7.230"),
    (dict(quant("CD","2","128"),training="1 epoch"),"75.55 13.709 11.966 9.917 7.123"),
    (dict(quant("BCD(k=2)","2","128"),training="1 epoch"),"68.732 13.662 11.873 9.822 7.094")],**ppl)
rows=[(dict(fp,notes="Gemma-1 prints 10.348 here and 10.384 in Tables 1 and 3."),['10.348', '10.683', '8.682', '7.948', '5.984', '5.298'])]
for (w,g),group in zip([("3",None),("3","128"),("4",None),("4","128")],[['2.885e4 11.666 11.823 12.570 17.928 6.169',
  '48.157 11.382 9.681 11.347 7.176 5.774',
  '19.614 11.301 9.551 10.920 7.002 5.739',
  '18.552 11.284 9.526 10.898 6.979 5.733'],
 ['21.815 11.338 9.655 11.597 8.342 5.847',
  '15.561 11.193 9.260 10.414 6.635 5.677',
  '13.496 11.182 9.237 10.273 6.655 5.656',
  '13.501 11.180 9.214 10.259 6.545 5.654',
  '14.827 11.220 9.290 10.706 6.635 5.686',
  '13.042 11.131 9.194 10.143 6.528 5.650',
  '13.004 11.131 9.199 10.138 6.527 5.647'],
 ['26.438 10.929 9.252 8.946 6.693 5.475',
  '13.355 10.896 8.923 8.764 6.249 5.417',
  '12.142 10.860 8.910 8.694 6.195 5.407',
  '12.048 10.863 8.899 8.691 6.192 5.405'],
 ['11.598 10.82 8.870 8.613 6.264 5.401',
  '11.086 10.784 8.786 8.498 6.112 5.377',
  '10.838 10.777 8.781 8.456 6.097 5.373',
  '10.797 10.775 8.786 8.454 6.097 5.372',
  '10.981 10.786 8.802 8.519 6.106 5.377',
  '10.766 10.776 8.778 8.436 6.092 5.371',
  '10.760 10.780 8.774 8.434 6.091 5.371']]):
    labels=["OWC"]+methods+(["OWC-CD","OWC-CD + CD","OWC-CD + BCD(k=2)"] if g else [])
    rows.extend((quant(m,w,g),v) for m,v in zip(labels,group))
table(8,"Table 2",gemma+palm,rows,**ppl)
table(8,"Table 3",gemma,[(fp,"10.384 10.683 8.682")]+[(dict(quant(t+" + "+m,"2"),format="INT2 per channel"),v)
    for t,group in [("QuIP",["25.941 13.695 11.909","24.025 13.172 11.479","19.167 13.144 11.547"]),
        ("FrameQuant",["26.262 12.941 10.958","19.726 12.748 10.785","18.242 12.674 10.608"])]
    for m,v in zip(methods,group)],**ppl)
table(8,"Table 4",[dict(col,group_size=g) for col in gemma[:2]+palm[1:2] for g in [None,"128"]],
    [(dict(method=m+" + AWQ"),v) for m,v in zip(methods,["25.695 14.539 11.331 11.158 7.381 6.519",
        "19.703 13.254 11.255 11.123 7.244 6.475","18.137 13.205 11.265 11.119 7.211 6.474"])],
    weight_bits="3",activation_bits="16",mixed_precision="FFN only",calibration="1280 examples, 2048 tokens each",**ppl)
table(9,"Table 5",[dict(benchmark=b) for b in ["FFN1","FFN2","Attn."]],[
    (dict(method=m,weight_bits=w),v) for w,group in [("3",["0.3 7.37 1.18","1.23 14.1 0.51","6.03 54.94 2.11"]),
        ("4",["0.3 7.35 1.18","1.65 17.87 0.64","14.54 133.34 4.64"])] for m,v in zip(methods,group)],
    model="Gemma-2 27B",activation_bits="16",metric="quantization runtime",direction="lower",unit="minutes",hardware="8 H100s")
table(9,"Table 6",gemma[:2],[(fp,"10.384 10.683")]+[(quant("BCD with "+m+" on FFN2","3",g),v)
    for g,group in [(None,["19.709 11.288","18.552 11.284"]),("128",["13.512 11.179","13.501 11.180"])]
    for m,v in zip(methods[1:],group)],**ppl)
coverage("Tables 1–6. PaLM2 comparators retained with their separate corpus label. Figure and inline results remain to check.")
