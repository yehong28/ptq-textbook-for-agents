# OWQ. Preserve printed uncertainty tokens, including stars for the small OPT models.
def cfg(name,b):
    c=dict(method=name,weight_bits=b.split(".")[0])
    if name.startswith("OWQ"):
        c.update(effective_bits=b,calibration="128 random C4 segments of 2048 tokens",mixed_precision="FP16 weak columns")
    return c
wiki=dict(benchmark="WikiText-2",metric="perplexity",direction="lower")
few=dict(benchmark="ARC-challenge, HellaSwag, MMLU",shots="25, 10, 5 respectively",metric="average score",unit="%",direction="higher",evaluator="EleutherAI lm-evaluation-harness")
grids=[[('full', '16', '27.65 22.00 14.63 12.47 10.86 10.13 9.56 9.34'),
  ('RTN', '4', '37.28 25.94 48.17 16.92 12.10 11.32 10.98 110'),
  ('OPTQ', '4', '32.05 23.87 15.47 12.83 11.14 10.29 9.57 9.34'),
  ('OWQ', '4.01', '29.47∗±.17 23.19∗±.16 15.01±.06 12.39±.02 10.87±.02 10.26±.02 9.50±.01 9.25±.04'),
  ('OPTQ', '3', '53.43 32.28 20.90 16.55 12.88 11.58 10.29 9.90'),
  ('OWQ', '3.01', '35.26∗±.61 26.59∗±.51 16.40±.15 13.21±.09 11.21±.05 11.48±.03 9.61±.02 9.28±.03'),
  ('OWQ+TS+AO', '3.01', '35.19∗±.68 25.86∗±.25 15.96±.18 13.28±.06 11.20±.05 11.14±.02 9.66±.06 9.31±.01'),
  ('OWQ', '3.1', '33.41±.25 26.00±.14 15.39±.06 12.98±.10 11.14±.03 10.38±.01 9.57±.02 9.30±.02')],
 [('full', '16', '5.68 5.09 4.10 3.53'),
  ('RTN', '4', '6.29 5.53 4.54 3.92'),
  ('OPTQ', '4', '6.10 5.36 4.45 4.10'),
  ('OWQ', '4.01', '5.94±.02 5.25±.00 4.25±.00 3.74±.02'),
  ('OPTQ', '3', '8.13 6.67 5.67 5.41'),
  ('OWQ', '3.01', '6.66±.04 5.66±.01 4.75±.02 4.25±.01'),
  ('OWQ', '3.1', '6.41±.01 5.56±.01 4.63±.01 4.09±.01')],
 [('full', '16', '26.78 28.77 36.34 40.27 44.22 45.34 47.97 49.86'),
  ('OWQ', '4.01', '26.67∗±.29 28.85∗±.11 36.48±.19 39.75±.05 43.94±.03 45.42±.14 47.83±.22 49.57±.07'),
  ('OPTQ', '4', '26.43 28.31 36.41 39.66 43.69 44.97 47.58 49.47'),
  ('OWQ', '3.1', '25.99±.28 27.77±.23 35.86±.13 38.93±.19 42.80±.07 44.50±.22 47.20±.28 49.02±.25'),
  ('OWQ', '3.01', '26.18∗±.40 27.91∗±.17 35.51±.24 38.79±.81 42.51±.26 44.62±.13 47.17±.20 48.84±.03'),
  ('OPTQ', '3', '26.00 27.78 34.01 37.16 41.63 43.70 46.65 48.01')],
 [('full', '16', '54.81 61.56 68.21 71.17'),
  ('OWQ', '4.01', '54.01±.04 60.54±.52 68.12±.15 70.30±.06'),
  ('OPTQ', '4', '52.91 59.90 66.96 69.92'),
  ('OWQ', '3.1', '51.93±.48 58.84±.36 66.18±.11 69.26±.29'),
  ('OWQ', '3.01', '50.21±.45 57.69±.21 66.21±.25 68.82±.29'),
  ('OPTQ', '3', '47.06 52.87 61.15 65.75')]]
for number,rows in enumerate(grids,1):
    names="OPT-125M OPT-350M OPT-1.3B OPT-2.7B OPT-6.7B OPT-13B OPT-30B OPT-66B" if number%2 else "LLaMA-7B LLaMA-13B LLaMA-30B LLaMA-65B"
    cells=[]
    for method,bits,s in rows:
        for model,t in zip(names.split(),s.split()):
            c=cfg(method,bits)
            if "∗" in t:
                c.update(effective_bits=None,notes="Printed under "+bits+" bits. Asterisk specifies 0.05 additional bits instead of 0.01.")
            cells.append((dict(c,model=model),[t]))
    table(6 if number<=2 else 7,"Table "+str(number),[{}],cells,**(wiki if number<=2 else few))
for names,blocks,values in [
    ("OPT-6.7B OPT-13B OPT-66B","k/q/v/o fc1 fc2",["3.07 3.11 2.84","2.31 1.53 1.65","2.15 2.04 2.23"]),
    ("LLaMA-7B LLaMA-13B LLaMA-65B","k/q/v/o up/gate down",["3.21 3.47 2.34","2.34 2.01 1.65","2.03 2.21 2.03"])]:
    table(7,"Table 5",[dict(model=n) for n in names.split()],[(dict(benchmark=op),s) for op,s in zip(blocks.split(),values)],
          metric="kernel latency overhead vs OPTQ",hardware="A100",unit="%",direction="lower",**cfg("OWQ","3.01"))
grouped=[('OPTQ', '3', '', '12.76 19.35 14.55 60.15'),
 ('OPTQ', '3', '1024', '12.05 18.01 13.89 64.44'),
 ('OPTQ', '3', '128', '11.55 17.26 13.43 64.96'),
 ('OWQ', '3.01', '', '11.22 16.32 13.23 69.94'),
 ('OWQ', '3.01', '1024', '11.18 16.32 13.19 68.91'),
 ('OWQ', '3.01', '128', '11.16 16.23 13.10 68.61'),
 ('OPTQ', '3', '', '8.08 14.13 10.26 64.33'),
 ('OPTQ', '3', '1024', '7.15 12.75 9.12 66.26'),
 ('OPTQ', '3', '128', '6.56 12.48 8.36 67.60'),
 ('OWQ', '3.01', '', '6.65 12.47 8.62 67.05'),
 ('OWQ', '3.01', '1024', '6.61 12.05 8.49 67.60'),
 ('OWQ', '3.01', '128', '6.40 11.72 8.18 69.57')]
for model,task,block in [("OPT-6.7B","LAMBADA",grouped[:6]),("LLaMA-7B","WinoGrande",grouped[6:])]:
    cols=[wiki,dict(wiki,benchmark="PTB"),dict(wiki,benchmark="C4"),dict(benchmark=task,metric="accuracy",direction="higher")]
    table(8,"Table 6",cols,[(dict(cfg(m,b),group_size=g or None),v) for m,b,g,v in block],model=model,notes="Bits column is nominal before group overhead.")
table(8,"Table 7",[dict(method="OWQ",protocol="Selection metric "+m) for m in ("lambda times squared error","lambda","squared error","sum of absolute weights")],
      [(dict(model="OPT-6.7B"),"11.23 11.25 13.08 14.77"),(dict(model="LLaMA-7B"),"6.64 6.76 11.57 10.12")],**wiki)
table(8,"Table 8",[cfg("OWQ",b) for b in "3.005 3.01 3.05 3.10 3.20 3.30".split()],
      [(wiki,"11.38 11.22 11.19 11.17 11.15 11.13"),(dict(metric="latency overhead",unit="%"),"2.89 2.91 4.19 6.21 6.86 8.69"),
       (dict(metric="memory overhead",unit="%"),"0.21 0.41 2.04 3.95 7.60 10.95")],
      model="OPT-6.7B",direction="lower",benchmark="effective bit-width sweep")
coverage("Main-text Tables 1–8. Retains printed uncertainties and exceptions to nominal precision. Additional fine-tuning plots and narrative comparisons remain untranscribed.")
