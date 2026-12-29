# AdaRound ICML. Keep each printed baseline where it appears.
acc=dict(benchmark="ImageNet",split="validation",metric="accuracy",direction="higher",unit="%")
rn=dict(acc,model="Resnet18",weight_bits="4")
table(3,"Table 1",[dict(protocol="First layer")],[(dict(method=m),s) for m,s in [
    ("Nearest","52.29"),("Ceil","0.10"),("Floor","0.10"),("Stochastic","52.06±5.52"),("Stochastic (best)","63.06")]],
    notes="Stochastic mean and SD and best of 100 choices.",**rn)
layers=[dict(protocol="First layer"),dict(protocol="All layers")]
table(6,"Table 2",layers,[(dict(method=m),s) for m,s in [
    ("Nearest","52.29 23.99"),("H(w) task loss","68.62±0.17 N/A"),("Local MSE loss","69.39±0.04 65.83±0.14"),
    ("Continuous relaxation","69.58±0.03 66.56±0.12")]],**rn)
table(7,"Table 3",layers,[(dict(method=m),s) for m,s in [("Sigmoid + T annealing","69.31±0.21 65.22±0.67"),
    ("Sigmoid + freg","69.58±0.03 66.25±0.15"),("Rect. sigmoid + freg","69.58±0.03 66.56±0.12")]],**rn)
for i,vals in [(4,[("Layer wise","66.56±0.12"),("Asymmetric","68.37±0.07"),("Asymmetric + ReLU","68.60±0.09")]),
               (5,[("Nearest","23.99"),("STE","66.63±0.06"),("AdaRound","68.60±0.09")]),
               (8,[("Nearest","23.99"),("Bias correction","38.87"),("AdaRound","68.60±0.09")])]:
    table(7 if i<8 else 8,"Table "+str(i),[{}],[(dict(method=m),v) for m,v in vals],**rn)
table(7,"Table 6",[dict(method="Nearest"),dict(method="AdaRound")],[
    (dict(protocol="Min-Max"),"0.23 61.96±0.04"),(dict(protocol="Weight MSE grid"),"23.99 68.60±0.09"),
    (dict(protocol="Output MSE grid"),"42.89 68.62±0.08")],**rn)
def cfg(name,w,a):
    return dict(method=name,weight_bits=w,activation_bits=a)
methods=[cfg("Full precision","32","32"),cfg("DFQ (Nagel et al.)","8","8"),cfg("Nearest","4","32"),
         dict(cfg("OMSE+opt","4","32"),protocol="Per-channel"),cfg("OCS","4","32"),cfg("AdaRound","4","32"),
         cfg("DFQ (our impl.)","4","8"),dict(cfg("Bias corr (Banner et al.)","4","8"),protocol="Per-channel"),cfg("AdaRound w/ act quant","4","8")]
values=["69.68 76.07 77.40 71.72","69.7 - - 71.2","23.99 35.60 1.67 8.09","67.12 74.67 73.66 -","- 66.2 4.8 -",
        "68.71±0.06 75.23±0.04 75.76±0.09 69.78±0.05†","38.98 52.84 - 46.57","67.4 74.8 59.5 -","68.55±0.01 75.01±0.05 75.72±0.09 69.25±0.06†"]
table(8,"Table 7",[dict(model=m) for m in ("Resnet18","Resnet50","InceptionV3","MobilenetV2")],list(zip(methods,values)),notes="Dagger indicates CLE preprocessing.",**acc)
table(9,"Table 9",[dict(model="DeeplabV3+ (MobileNetV2 backend)")],list(zip([methods[0],methods[1],cfg("Nearest","4","8"),methods[6],methods[5],methods[8]],
      ["72.94","72.33","6.09","14.45","70.89±0.33","70.86±0.37"])),benchmark="Pascal VOC",metric="mIOU",direction="higher",unit="%")
coverage("All nine main-text tables, including repeated rounding ablations, CLE flags and segmentation results. Figure traces and additional narrative comparisons not digitized.")
