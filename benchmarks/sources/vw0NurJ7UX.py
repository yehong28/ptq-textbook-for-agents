models=["Llama-2-7B","Llama-2-13B","Llama-2-70B","Llama-3-8B","Llama-3-70B"]
cols=[dict(benchmark="WikiText2",metric="perplexity",direction="lower",protocol="Context 2048"),
    dict(benchmark="5 commonsense tasks",metric="average accuracy",direction="higher",shots="0")]
def setting(m,t,a):
    if t=="FP16":return dict(method=t,model=m,weight_bits="16",activation_bits="16",format="FP16")
    d=dict(method=t,weight_bits="4",activation_bits=a,kv_bits="4",model=m,
        format="Static" if t.startswith("PrefixQuant") else "Dynamic")
    if t=="Atom":d.update(group_size="128",notes="Group size applies to weights and activations")
    if t.startswith("PrefixQuant"):d.update(training="Grid search only" if t.endswith("FT") else "Block output MSE, 512 Pile samples with context 1024")
    return d
for i,(a,group) in enumerate([("4",['5.47 69.04',
 '6.12 59.73',
 '6.19 64.69',
 '6.20 66.25',
 '5.95 65.35',
 '6.22 66.84',
 '6.01 66.37',
 '4.88 71.73',
 '5.31 63.51',
 '5.45 69.01',
 '5.39 69.13',
 '5.24 69.24',
 '5.50 69.92',
 '5.32 70.36',
 '3.32 76.72',
 '3.73 67.52',
 '3.83 75.43',
 '3.77 74.75',
 '3.70 75.19',
 '4.41 73.29',
 '3.81 75.48',
 '6.14 72.71',
 '7.76 -',
 '8.41 65.15',
 '8.14 67.13',
 '7.36 68.23',
 '7.93 68.37',
 '7.43 71.08',
 '2.85 80.03',
 '6.82 68.39',
 '5.67 74.89',
 '5.23 76.40',
 '4.41 77.18']),("8",['5.75 67.22',
 '5.73 67.11',
 '5.76 67.86',
 '5.68 68.90',
 '5.12 70.56',
 '5.07 69.96',
 '5.08 71.07',
 '5.07 71.25',
 '3.52 75.91',
 '3.46 76.31',
 '3.60 75.00',
 '3.50 76.50',
 '6.89 71.35',
 '6.80 71.68',
 '6.90 70.29',
 '6.62 72.46',
 '4.36 78.12',
 '3.73 78.92',
 '3.55 77.82',
 '3.43 78.70'])],3):
    settings=[]
    for m in models:
        names=["QoQ","QuaRot"] if a=="8" else ["FP16","QuaRot","DuQuant"] if m=="Llama-3-70B" else ["FP16","Atom","QuaRot","DuQuant","SpinQuant"]
        settings.extend(setting(m,t,a) for t in names+["PrefixQuant w/o FT","PrefixQuant"])
    assert len(group)==len(settings)
    table(i+5,"Table "+str(i),cols,list(zip(settings,group)),notes="Calibration shading cannot be recovered from plain text. Static/dynamic describes activations and also cache in Table 3.")
coverage("Tables 3 and 4. The gray shading for WikiText2 calibration is unresolved. Ablation and inline scores pending.")
