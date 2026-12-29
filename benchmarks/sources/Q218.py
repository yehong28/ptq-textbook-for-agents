a,b=[['0.341±0.002 0.792±0.003 0.360±0.002 0.818±0.003 0.375±0.002 0.832±0.003',
  '0.345±0.002 0.796±0.003 0.366±0.002 0.823±0.003 0.379±0.002 0.836±0.003',
  '0.352±0.002 0.804±0.003 0.372±0.002 0.828±0.003 0.384±0.002 0.840±0.003',
  '0.359±0.002 0.811±0.003 0.371±0.002 0.830±0.003 0.387±0.002 0.842±0.003',
  '0.357±0.002 0.812±0.003 0.381±0.002 0.832±0.003 0.389±0.002 0.840±0.003',
  '0.369±0.001 0.826±0.002 0.386±0.001 0.842±0.002 0.395±0.001 0.850±0.002',
  '0.374±0.001 0.831±0.002 0.392±0.001 0.848±0.002 0.399±0.001 0.854±0.002'],
 ['0.395±0.005 0.482±0.008 0.315±0.009 0.583±0.007 0.264±0.005 0.351±0.012 0.248±0.009',
  '0.408±0.004 0.491±0.007 0.328±0.008 0.590±0.006 0.272±0.004 0.364±0.010 0.253±0.008',
  '0.420±0.004 0.503±0.006 0.339±0.007 0.601±0.005 0.281±0.003 0.378±0.009 0.260±0.007',
  '0.435±0.003 0.510±0.005 0.347±0.006 0.612±0.004 0.289±0.003 0.392±0.008 0.268±0.006',
  '0.443±0.003 0.518±0.004 0.354±0.005 0.620±0.003 0.295±0.002 0.401±0.007 0.274±0.005']]
shared=dict(model="ColBERT-style retriever",direction="higher")
table(8,"Table 2",[dict(metric=k,protocol=budget+" B/token nominal, mean ± SD over 3 seeds") for budget in "248" for k in ["MRR@10","Recall@10"]],
    [(dict(method=m),v) for m,v in zip(["PQ","OPQ","Token-wise conditional (RQ, recon)","Token-wise conditional (RQ, rank)",
    "PLAID","CrossQ","CrossQ + Fine-Tuning"],a)],benchmark="MS MARCO",notes="PLAID matches the candidate budget only. The other rows are matched on nominal footprint.",**shared)
table(8,"Table 3",[dict(benchmark=b) for b in ["MSMARCO","TREC-COVID","NFCorpus","HotpotQA","FiQA","ArguAna","Touché-2020"]],
    [(dict(method=m),v) for m,v in zip(["OPQ (token-wise)","Token-wise conditional","PLAID","CrossQ","CrossQ + light FT"],b)],
    metric="nDCG@10",protocol="4 B/token, mean ± SD over 3 seeds",**shared)
table(9,"Table 5",[{}],[(dict(method=m),v) for m,v in zip(["CrossQ","CrossQ minus context","CrossQ minus listwise KL",
    "CrossQ minus context and listwise","CrossQ minus context and ranking"],["0.386","0.371","0.377","0.364","0.358"])],
    metric="MRR@10",benchmark="MS MARCO",protocol="4 B/token",**shared)
coverage("Tables 2, 3 and 5. Budget is in bytes per token, not weight bits. Diagnostic correlations, relative deltas and inline results pending.")
