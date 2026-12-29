# LoPRo. Task abbreviations are defined in §4.1.
models=["LLaMA2-7B","LLaMA2-13B","LLaMA3-8B","Mixtral-8x7B"]
full=["FP16","GPTQ","GPTVQ","LQER","OminiQ","Quip#","LoPRo","LoPRo v"]
methods=[full,full,full[:3]+full[4:],full[:3]+["MoEQ","LoPRo","LoPRo v"]]
cols=[dict(benchmark="WikiText2",metric="Perplexity",direction="lower")]+[
    dict(benchmark=t,metric="Accuracy",direction="higher",shots="0")
    for t in ["ARC-challenge","ARC-easy","Winogrande","PIQA"]]
for bit,block in zip(["2","3"],[[('16', '5.12 43.4 76.3 69.1 78.4'),
  ('2.13', '50.8 20.9 34.9 52.3 57.2'),
  ('2.13', '6.89 30.2 64.3 64.1 72.1'),
  ('2.80', '10.3 33.1 60.4 61.2 70.7'),
  ('2.13', '15.0 28.8 58.1 59.1 70.2'),
  ('2.00', '8.22 29.9 61.3 61.7 69.6'),
  ('2.17', '7.39 31.2 62.8 63.8 71.1'),
  ('2.17', '6.53 34.6 69.0 66.5 72.7'),
  ('16', '4.57 49.1 77.4 73.9 81.4'),
  ('2.13', '43.8 23.3 43.3 54.7 61.3'),
  ('2.13', '5.78 38.7 73.6 68.5 75.4'),
  ('2.64', '8.42 33.2 65.8 66.4 73.1'),
  ('2.13', '11.1 31.3 62.3 65.6 72.3'),
  ('2.00', '6.06 36.2 68.6 63.6 74.2'),
  ('2.17', '6.48 33.6 69.0 66.3 72.4'),
  ('2.17', '5.79 38.8 74.2 68.0 75.4'),
  ('16', '5.54 50.2 80.1 73.5 79.7'),
  ('2.13', '2e2 21.1 29.3 52.1 54.4'),
  ('2.13', '9.32 31.3 57.3 68.3 67.8'),
  ('2.13', '54.1 19.3 36.1 51.9 59.0'),
  ('2.00', '10.9 30.8 57.1 67.0 67.5'),
  ('2.17', '10.8 30.5 58.9 62.2 68.2'),
  ('2.17', '8.95 37.0 69.2 68.0 71.4'),
  ('16', '3.84 62.0 87.3 75.3 83.5'),
  ('2.13', '14.1 26.6 35.7 49.5 57.7'),
  ('2.13', '5.28 42.0 71.6 66.5 75.9'),
  ('3.00', '4.90 - - - -'),
  ('2.17', '5.25 53.2 81.8 72.0 78.1'),
  ('2.17', '4.80 55.8 82.9 74.0 80.5')],
 [('16', '5.12 43.4 76.3 69.1 78.4'),
  ('3.13', '8.06 31.1 58.5 59.2 71.5'),
  ('3.13', '5.61 39.9 74.1 69.1 76.2'),
  ('3.28', '5.72 40.4 74.2 68.4 74.9'),
  ('3.13', '5.81 40.8 74.5 67.5 77.7'),
  ('3.00', '5.79 40.2 75.1 67.0 76.2'),
  ('3.17', '5.43 41.0 74.9 68.9 76.3'),
  ('3.17', '5.45 41.0 74.8 69.1 76.7'),
  ('16', '4.57 49.1 77.4 73.9 81.4'),
  ('3.13', '5.85 38.5 65.7 63.9 76.5'),
  ('3.13', '4.92 44.5 75.2 72.0 77.8'),
  ('3.24', '5.12 42.3 76.7 71.2 77.4'),
  ('3.13', '5.11 42.0 77.9 71.3 78.0'),
  ('3.00', '4.90 42.2 76.6 71.5 77.6'),
  ('3.17', '4.84 44.9 78.7 71.1 78.5'),
  ('3.17', '4.87 44.5 77.4 71.0 78.3'),
  ('16', '5.54 50.2 80.1 73.5 79.7'),
  ('3.13', '7.81 37.7 70.5 71.1 74.9'),
  ('3.13', '6.78 45.1 76.7 72.5 77.8'),
  ('3.13', '7.01 42.2 72.4 71.3 75.5'),
  ('3.00', '6.75 45.2 75.2 72.3 78.0'),
  ('3.17', '6.31 44.1 75.9 73.0 77.5'),
  ('3.17', '6.41 45.3 76.8 71.9 78.4'),
  ('16', '3.84 62.0 87.3 75.3 83.5'),
  ('3.13', '4.71 52.1 69.3 74.4 80.9'),
  ('3.13', '4.27 54.9 72.9 74.8 82.6'),
  ('3.00', '4.90 - - - -'),
  ('3.17', '4.15 61.0 85.3 77.0 83.3'),
  ('3.17', '4.16 60.6 86.5 76.7 82.9')]]):
    table(8,"Table 1",cols,[(dict(model=model,method=m,effective_bits=b),v)
        for (model,m),(b,v) in zip([(model,m) for model,mm in zip(models,methods) for m in mm],block)],
        protocol=bit+"-bit comparison panel",notes="MoEQ is MoEQuant++. Repeated FP16 and MoEQ entries retained across bit panels.")
for model,rank,block in [
    ("LLaMA2-7B","32(8)",["6.79 34.6 65.1 63.8 75.1","6.28 37.4 70.1 66.5 75.0","6.06 38.1 70.9 64.8 76.1",
                           "5.47 40.6 75.8 67.9 76.9","5.37 42.8 76.0 68.9 77.2"]),
    ("LLaMA2-13B","2(8)",["5.72 38.7 68.5 67.9 76.0","5.42 40.1 71.2 68.8 78.1","5.34 42.8 75.6 68.5 78.9",
                           "4.88 45.4 76.4 71.4 79.2","4.80 46.2 77.9 71.7 80.1"])]:
    table(9,"Table 2",cols,[(dict(method=m,effective_bits=b,protocol="Low-rank rank(bit) = "+r),v)
        for m,b,r,v in zip(["CALDERA","RILQ","LoPRo v -FT","RILQ","LoPRo v -FT"],
                        ["2.2","2.2","2.2","3.2","3.2"],["128(4)","32(16)","32(8)","32(16)",rank],block)],
        model=model,training="Fine-tuned. LoPRo uses RILQ.",
        notes="The final 13B rank is printed as 2(8), which differs from 32(8) for 7B.")
table(9,"Table 3",[dict(metric="Quantization time")],[
    (dict(method=m,model=model,unit=t[-1] if t!="NA" else None),t[:-1] if t!="NA" else t)
    for m,block in [("GPTQ","25.2m 40.5m 2.6h"),("GPTVQ","1.5h 3.7h NA"),("LQER","45.2m 1.2h NA"),
        ("AQLM","11.1h 22.7h NA"),("OminiQ","3.1h 5.3h NA"),("LoPRo","26.4m 44.5m 2.0h"),("LoPRo v","32.2m 56m 2.4h")]
    for model,t in zip([models[0],models[1],models[3]],block.split())
],benchmark="Quantization",direction="lower",notes="m is minutes and h is hours. NA combines OOM with unavailable implementations.")
table(9,"Table 4",[
    dict(method="Baseline",metric="Decode throughput",unit="token/s",direction="higher"),
    dict(method="LoPRo",metric="Decode throughput",unit="token/s",direction="higher")
]+[dict(method="LoPRo",metric="Latency "+m,unit="%",direction="lower") for m in ["Rotation","Low-rank","Total"]],[
    (dict(model="7b" if i<3 else "13b",protocol="Batch "+["1","16","64"][i%3]),v) for i,v in enumerate([
        "93.3 83.7 4.3 6.0 10.3","368.6 334.5 3.7 5.6 9.3","450.0 412.8 3.2 5.1 8.3",
        "62.4 56.1 3.9 6.2 10.1","274.4 252.4 3.3 4.7 8.0","388.4 358.2 2.9 4.9 7.8"])
],benchmark="Decoding",notes="Latency columns are percentages in the paper.")
coverage("Tables 1–4 on pp. 8–9. The table-specific model labels and rank strings are preserved. Ablations, remaining figures and appendix excluded.")
