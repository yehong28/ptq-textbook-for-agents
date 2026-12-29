rows=[(dict(method="Full Precision",weight_bits="32",activation_bits="32"),"1 1 10.96 0.315 9.77 0.336")]
for method,block in zip(["PTQD","Q-Diffusion","TFMQ-DM","DGQ","TAQ"],[['4 16 32.78 0.254 32.25 0.251',
  '8 32 34.36 0.243 37.61 0.242',
  '4 32 242.11 0.072 244.84 0.077',
  '8 64 253.52 0.068 247.66 0.074'],
 ['4 16 27.16 0.261 23.44 0.267',
  '8 32 30.82 0.255 30.97 0.260',
  '4 32 223.11 0.082 218.93 0.084',
  '8 64 231.83 0.073 232.19 0.075'],
 ['4 16 24.34 0.279 21.66 0.299',
  '8 32 31.69 0.266 29.47 0.279',
  '4 32 167.22 0.138 173.51 0.141',
  '8 64 192.48 0.122 189.39 0.119'],
 ['4 16 15.24 0.291 13.26 0.317', '8 32 22.45 0.283 20.43 0.287', '4 32 53.39 0.248 55.13 0.244', '8 64 64.11 0.241 67.42 0.247'],
 ['4 16 11.03 0.297 10.49 0.327', '8 32 13.74 0.292 12.37 0.310', '4 32 38.84 0.264 36.91 0.265', '8 64 47.73 0.257 45.38 0.259']]):
    for (w,a),v in zip([("8","8"),("4","8"),("8","4"),("4","4")],block):
        rows.append((dict(method=method,weight_bits=w,activation_bits=a),v))
table(7,"Table 1",[
    dict(benchmark="Parameter storage",metric="Storage reduction factor",unit="× smaller",direction="higher"),
    dict(benchmark="Bit-Op",metric="Bit-Op reduction factor",unit="× fewer",direction="higher")
]+[dict(benchmark=b,metric=m,direction=d) for b in ("MS-COCO","PartiPrompts") for m,d in (("FID","lower"),("CLIP","higher"))],
    rows,model="Personalized diffusion checkpoints",protocol="Check-in selection",
    notes="Reported factors are relative to 32/32. TAQ exempts personalized triggers from K/V quantization.")
coverage("Table 1, p. 7, both prompt sets and both efficiency factors. Selection, ablation and human evaluation results remain outside this extraction.")
