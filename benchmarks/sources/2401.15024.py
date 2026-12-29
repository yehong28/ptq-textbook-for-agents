# SliceGPT and pruning controls are included for comparison.
models="OPT-125M OPT-1.3B OPT-2.7B OPT-6.7B OPT-13B OPT-30B OPT-66B LLAMA-2-7B LLAMA-2-13B LLAMA-2-70B"
table(8,"Table 1",[dict(model=m) for m in models.split()],[(dict(method=m),v) for m,v in [('Dense', '27.64 14.61 12.46 10.85 10.12 9.56 9.33 5.47 4.88 3.32'),
 ('SparseGPT 2:4', '45.07 29.61 14.90 13.00 11.80 10.53 10.22 8.69 7.07 4.98'),
 ('SliceGPT (10%)', '29.34 15.10 12.75 10.92 10.27 9.65 9.43 5.89 5.21 3.69'),
 ('SliceGPT (20%)', '34.26 16.43 13.73 11.48 10.66 9.87 9.57 6.64 5.81 4.25'),
 ('SliceGPT (25%)', '37.74 17.46 14.56 11.90 10.94 10.04 9.68 7.24 6.30 4.60'),
 ('SliceGPT (30%)', '43.98 19.09 15.83 12.51 11.33 10.27 9.85 8.12 6.99 5.05')]],
      benchmark="WikiText2",metric="perplexity",direction="lower",notes="Pruning comparison, 1024 calibration sequences of length 2048 for SliceGPT.")
cols=[dict(model=m,metric=k,unit=u) for m in ("OPT-66B","LLAMA-2-70B") for k,u in [
    ("average inference time per token","ms"),("GPU count","GPUs"),("total compute","GPUms")]]
table(10,"Table 2",cols,[(dict(method=m,hardware=h),v) for m,h,v in [
    ("Dense","A100 40GB","114 4 456 125 4 500"),("SliceGPT 25%","A100 40GB","102 3 306 110 3 330"),
    ("Dense","Quadro RTX6000 24GB","237 6 1422 252 7 1764"),("SliceGPT 25%","Quadro RTX6000 24GB","204 5 1020 215 5 1075")]],
    benchmark="generation",protocol="batch 1, length 128",direction="lower")
for m,h1,h2,s in [("LLAMA-2-7B","1 H100 80GB","1 H100 80GB","0h44m 0h23m 1h07m"),
                  ("LLAMA-2-13B","1 H100 80GB","1 H100 80GB","1h08m 0h44m 1h52m"),
                  ("LLAMA-2-70B","1 H100 80GB","4 H100 80GB","3h31m 1h35m 5h06m"),
                  ("Phi-2","1 V100 32GB","1 V100 32GB","0h49m 1h59m 2h48m")]:
    table(10,"Table 3",[dict(metric="slicing time",hardware=h1),dict(metric="recovery time",hardware=h2),dict(metric="total time",hardware=h1+" then "+h2)],
          [(dict(model=m),s)],unit="hours and minutes",method="SliceGPT 30%",training="Alpaca recovery fine-tuning",
          calibration=("2048" if m=="Phi-2" else "1024")+" sequences of length 2048",benchmark="compression",direction="lower")
coverage("Three main-text tables on pruning and recovery. No bit widths assigned. Plots and throughput commentary outside the tables not digitized.")
