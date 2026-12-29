"""Hold token vectors fixed while changing their assignment to short or long documents.

This extension deliberately assigns lengths after drawing activations. It isolates
the effect of sample weighting from any real positional or attention effect.
"""
from gptq_grid import np, D, ROWS, SEEDS, factor, quantize, write

# 20 sequences of 16 tokens and 20 of 64. Domain A has 320 of 1600 positions.
# (number of short A documents, number of long A documents)
ARMS = {"A short only": (20,0), "balanced length within domains": (4,4), "A long only": (0,5)}
res = []
for seed in range(SEEDS):
    rng = np.random.default_rng(42700+seed)
    w = rng.standard_normal((ROWS,D))/np.sqrt(D)
    a,b = [rng.standard_normal((12,D))/np.sqrt(12) for _ in range(2)]
    for scenario in ("different covariance", "same covariance"):
        def draw(n,mix):
            return (rng.standard_normal((n,D))+2*rng.standard_normal((n,12))@mix)/np.sqrt(5)
        xb = b if scenario=="different covariance" else a
        da,db = draw(320,a),draw(1280,xb)
        ta,tb = draw(1024,a),draw(1024,xb)
        # Precompute sufficient statistics on held-out tokens.
        tests = [x.T@x/len(x) for x in (ta,tb)]
        def test(q):
            e = w - q
            return np.array([np.sum((e@g)*e)/np.sum((w@g)*w) for g in tests])
        def fit(gram):
            return quantize(w, factor(gram),32,128,"block_start")
        tokens = np.concatenate([da,db])
        base_gram = tokens.T @ tokens / len(tokens)
        q,c,_ = fit(base_gram)
        initial = test(q)
        # Splitting the same A or B population into different windows alters
        # finite-sample weights. Use ten extra paired splits for the mixed arm.
        for arm,(nsa,nla) in ARMS.items():
            assert 16*nsa + 64*nla == len(da)
            for split in range(11 if nsa==4 else 1):
                xa = da[rng.permutation(len(da))]
                xb_tokens = db[rng.permutation(len(db))]
                short = np.concatenate([xa[:16*nsa],xb_tokens[:16*(20-nsa)]])
                long = np.concatenate([xa[16*nsa:],xb_tokens[16*(20-nsa):]])
                assert len(short)==320 and len(long)==1280
                gs,gl = short.T@short/len(short),long.T@long/len(long)
                np.testing.assert_allclose(.2*gs+.8*gl,base_gram,rtol=0,atol=1e-12)
                fq,fc,_ = fit(.5*(gs+gl))
                losses = test(fq)
                res.append(dict(seed=seed,scenario=scenario,arm=arm,split=split,
                     document_weight_A=(nsa+nla)/40,token_weight_A=.2,
                     change_A_pct=100*(losses[0]/initial[0]-1),
                     change_B_pct=100*(losses[1]/initial[1]-1),
                     balanced_change_pct=100*(losses.mean()/initial.mean()-1),
                     changed_codes_pct=100*np.mean(c!=fc)))
write("partitions.csv",res)
out = []
draws = np.random.default_rng(918).integers(SEEDS,size=(10000,SEEDS))
for scenario in ("different covariance","same covariance"):
    for arm in ARMS:
        part = [r for r in res if r["scenario"]==scenario and r["arm"]==arm]
        one = dict(scenario=scenario,arm=arm,paired_seeds=SEEDS,splits_per_seed=len(part)//SEEDS,
                   token_weight_A=part[0]["token_weight_A"],document_weight_A=part[0]["document_weight_A"])
        for k in ("change_A_pct","change_B_pct","balanced_change_pct","changed_codes_pct"):
            # Respect the pairing. A seed is one unit regardless of split count.
            values = np.array([np.mean([r[k] for r in part if r["seed"]==seed]) for seed in range(SEEDS)])
            one[k] = values.mean()
            one[k+"_lo"],one[k+"_hi"] = np.percentile(values[draws].mean(axis=1),[2.5,97.5])
        out.append(one)
write("partition_summary.csv",out)
for r in out:
    print(r["scenario"],r["arm"],*(round(r[k],3) for k in ("change_A_pct","change_B_pct","balanced_change_pct")))
