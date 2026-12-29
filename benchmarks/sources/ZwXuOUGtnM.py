cols=[dict(benchmark=t,metric="accuracy",direction="higher",shots="0") for t in ("WinoGrande","PIQA","HellaSwag","ARC-e","ARC-c","MMLU")]+[
    dict(benchmark=t,metric="perplexity",direction="lower") for t in ("WikiText-2","C4")]
for m,group in zip(["LLaMA2-7B","LLaMA2-13B"],[['69.06 78.07 57.14 76.30 43.34 41.84 5.47 6.97',
  '48.93 57.13 28.15 32.11 20.22 22.97 36.77 79.06',
  '49.57 52.39 0.11 38.89 20.73 22.95 37.32 78.76',
  '51.54 57.40 30.11 38.89 20.73 22.95 37.32 78.76',
  '51.07 59.25 30.11 38.89 20.73 22.95 37.32 78.76',
  '55.40 65.15 46.89 58.56 29.20 24.72 16.43 23.10',
  '62.27 68.97 48.43 62.58 29.86 26.68 15.40 16.61'],
 ['72.14 79.11 60.04 79.46 48.46 52.10 4.88 6.47',
  '52.09 62.24 34.80 42.59 21.25 23.00 20.05 19.10',
  '49.57 53.26 25.81 23.04 23.04 26.89 1.2e5 9.5e4',
  '52.17 62.89 40.16 48.23 24.66 22.95 17.22 27.74',
  '55.72 65.45 39.65 51.56 25.85 23.79 13.75 14.71',
  '58.22 56.96 44.34 51.28 25.57 26.85 17.10 19.85',
  '62.91 69.28 50.10 62.64 30.49 29.83 10.24 12.48']]):
    table(8,"Table 1",cols,[(dict(method=t,weight_bits="16" if t=="FP16" else "2",format="FP16" if t=="FP16" else None),v)
          for t,v in zip("FP16 GPTQ AWQ OmniQuant QuIP SpinQuant ButterflyQuant".split(),group)],model=m,activation_bits="16",
          notes="The caption credits some scores to Zhao et al. (2025) without specifying individual cells. Retains repeated values and the 0.11 AWQ HellaSwag score on 7B.")
coverage("Table 1 as printed. Figures and inline comparisons remain to check.")
