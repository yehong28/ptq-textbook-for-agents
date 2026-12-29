# QuantEase. Keep the separate smaller typeset value rather than guessing its definition.
opt="OPT-350m OPT-1.3b OPT-2.7b OPT-6.7b OPT-13b OPT-66b".split()
bloom="BLOOM-560m BLOOM-1b1 BLOOM-1b7 BLOOM-3b BLOOM-7b1".split()
def panel(i,models,full,bits,groups):
    rows=[(dict(model=model,method="full"),v) for model,v in zip(models,full.split())]
    for w,g in zip(bits,groups):
        for model,values in zip(models,g):
            for m,t,extra in values:
                note="Adjacent small-print value "+extra+" (meaning unverified)" if extra else None
                rows.append((dict(model=model,method=m.split()[0],weight_bits=w,mixed_precision="Outlier budget "+m.split()[1] if " " in m else None,notes=note),t))
    table(8 if i<3 else 9,"Table "+str(i),[{}],rows,benchmark="WikiText2",direction="lower",metric="perplexity",
        calibration="C4",protocol="No grouping",hardware="1 NVIDIA V100 32GB")
panel(1,opt,"22.00 14.62 12.47 10.86 10.13 9.34","34",[[[('RTN', '64.56', None), ('AWQ', '32.38', '0.11'), ('GPTQ', '33.60', '0.34'), ('QuantEase', '31.52', '0.36')],
  [('RTN', '1.33e4', None), ('AWQ', '53.63', '0.45'), ('GPTQ', '21.51', '0.13'), ('QuantEase', '21.30', '0.23')],
  [('RTN', '1.56e4', None), ('AWQ', '201', '6'), ('GPTQ', '17.02', '0.17'), ('QuantEase', '16.75', '0.24')],
  [('RTN', '6.00e3', None), ('AWQ', '19.00', '0.12'), ('GPTQ', '15.16', '0.01'), ('QuantEase', '12.95', '0.04')],
  [('RTN', '3.36e3', None), ('AWQ', '13.90', '0.02'), ('GPTQ', '11.90', '0.06'), ('QuantEase', '12.41', '0.02')],
  [('RTN', '6.12e3', None), ('AWQ', 'OOM', None), ('GPTQ', 'OOM', None), ('QuantEase', '13.08', '0.38')]],
 [[('RTN', '25.94', None), ('AWQ', '24.05', '0.03'), ('GPTQ', '24.29', '0.11'), ('QuantEase', '23.91', '0.05')],
  [('RTN', '48.19', None), ('AWQ', '15.67', '0.04'), ('GPTQ', '15.44', '0.03'), ('QuantEase', '15.28', '0.04')],
  [('RTN', '16.92', None), ('AWQ', '13.16', '0.01'), ('GPTQ', '12.80', '0.04'), ('QuantEase', '13.05', '0.01')],
  [('RTN', '12.10', None), ('AWQ', '11.30', '0.01'), ('GPTQ', '11.46', '0.04'), ('QuantEase', '11.21', '0.01')],
  [('RTN', '11.32', None), ('AWQ', '10.36', '0.01'), ('GPTQ', '10.34', '0.01'), ('QuantEase', '10.32', '0.01')],
  [('RTN', '110.52', None), ('AWQ', 'OOM', None), ('GPTQ', 'OOM', None), ('QuantEase', '9.47', '0.02')]]])
panel(2,bloom,"22.41 17.68 15.39 13.48 11.37","34",[[[('RTN', '56.99', None), ('GPTQ', '32.36', '0.07'), ('QuantEase', '31.52', '0.10')],
  [('RTN', '50.07', None), ('GPTQ', '25.18', '0.06'), ('QuantEase', '23.91', '0.02')],
  [('RTN', '63.50', None), ('GPTQ', '21.43', '0.07'), ('QuantEase', '20.03', '0.05')],
  [('RTN', '39.29', None), ('GPTQ', '17.50', '0.04'), ('QuantEase', '17.21', '0.04')],
  [('RTN', '17.37', None), ('GPTQ', '13.73', '0.03'), ('QuantEase', '13.43', '0.04')]],
 [[('RTN', '25.89', None), ('GPTQ', '24.02', '0.03'), ('QuantEase', '23.97', '0.03')],
  [('RTN', '19.98', None), ('GPTQ', '18.90', '0.02'), ('QuantEase', '18.90', '0.01')],
  [('RTN', '16.97', None), ('GPTQ', '16.41', '0.02'), ('QuantEase', '16.11', '0.03')],
  [('RTN', '14.75', None), ('GPTQ', '14.10', '0.01'), ('QuantEase', '14.18', '0.01')],
  [('RTN', '12.10', None), ('GPTQ', '11.74', '0.01'), ('QuantEase', '11.69', '0.01')]]])
panel(3,opt[:-1],"22.00 14.62 12.47 10.86 10.13","332",[[[('QuantEase', '31.52', '0.12')],
  [('QuantEase', '21.30', '0.23')],
  [('QuantEase', '16.75', '0.24')],
  [('QuantEase', '12.95', '0.04')],
  [('QuantEase', '12.41', '0.02')]],
 [[('SpQR 1%', '31.67', '0.43'), ('QuantEase 0.5%', '27.52', '0.05'), ('QuantEase 1%', '26.48', '0.12')],
  [('SpQR 1%', '18.17', '0.16'), ('QuantEase 0.5%', '16.68', '0.14'), ('QuantEase 1%', '16.25', '0.05')],
  [('SpQR 1%', '14.50', '0.07'), ('QuantEase 0.5%', '13.72', '0.04'), ('QuantEase 1%', '13.70', '0.10')],
  [('SpQR 1%', '11.95', '0.02'), ('QuantEase 0.5%', '11.49', '0.02'), ('QuantEase 1%', '11.48', '0.03')],
  [('SpQR 1%', '10.96', '0.01'), ('QuantEase 0.5%', '10.70', '0.01'), ('QuantEase 1%', '10.37', '0.01')]],
 [[('SpQR 2%', '323', '7'), ('QuantEase 2%', '158', '4')],
  [('SpQR 2%', '155', '3'), ('QuantEase 2%', '36.4', '0.8')],
  [('SpQR 2%', '70.5', '2.7'), ('QuantEase 2%', '24.2', '0.1')],
  [('SpQR 2%', '34.0', '1.2'), ('QuantEase 2%', '19.0', '0.2')],
  [('SpQR 2%', '22.3', '0.2'), ('QuantEase 2%', '19.3', '0.2')]]])
coverage("Tables 1–3. Adjacent smaller numbers remain in notes with their role unverified. No distribution or confidence interval assumed. Figure and prose results pending.")
