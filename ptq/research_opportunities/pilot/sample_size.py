"""Does a simple effective sample size predict a synthetic reweighting penalty?"""
from gptq_grid import np, D, ROWS, SEEDS, factor, quantize, write

output = []
for seed in range(SEEDS):
    rng = np.random.default_rng(24910+seed)
    w = rng.standard_normal((ROWS,D))/np.sqrt(D)
    mix = rng.standard_normal((12,D))/np.sqrt(12)
    def draw(n):
        return (rng.standard_normal((n,D))+2*rng.standard_normal((n,12))@mix)/np.sqrt(5)
    test = draw(4096)
    held = test.T@test/len(test)
    denom = np.sum((w@held)*w)

    def loss(g):
        q = quantize(w, factor(g),32,128,"block_start")[0]
        diff = w-q
        return np.sum((diff@held)*diff)/denom

    # New draws for each budget, same activations in both main arms.
    for n in (800,1600,3200,6400):
        x = draw(n)
        small = x[:n//5]
        large = x[n//5:]
        base = loss(x.T@x/n)
        for alpha in (.2,.35,.5):
            effective = 1/(alpha**2 / len(small) + (1-alpha)**2 / len(large))
            k = round(effective)
            gram = alpha*(small.T@small)/len(small)+(1-alpha)*(large.T@large)/len(large)
            weighted = loss(gram)
            if alpha==.2:
                np.testing.assert_allclose(weighted,base,atol=1e-13,rtol=0)
                subset = base
            else:
                # Subsampling without replacement within a seed supplies an equally
                # weighted control. No dependence on activation or weight values.
                sub = x[rng.permutation(n)[:k]]
                subset = loss(sub.T@sub/k)
            output.append(dict(seed=seed,positions=n,short_weight=alpha,variance_equivalent_positions=k,
                all_loss=base,weighted_loss=weighted,subset_loss=subset,
                weighted_vs_all_pct=100*(weighted/base-1),subset_vs_all_pct=100*(subset/base-1),
                weighted_vs_subset_pct=100*(weighted/subset-1)))
write("sample_sizes.csv",output)
summary=[]
indices = np.random.default_rng(156).integers(SEEDS,size=(10000,SEEDS))
for n in (800,1600,3200,6400):
    for alpha in (.2,.35,.5):
        sel=[r for r in output if r["short_weight"]==alpha and r["positions"]==n]
        row=dict(positions=n,short_weight=alpha,variance_equivalent_positions=sel[0]["variance_equivalent_positions"],
                 seeds=len(sel))
        for field in ("weighted_vs_all_pct","subset_vs_all_pct","weighted_vs_subset_pct"):
            values=np.array([s[field] for s in sel])
            row[field]=values.mean()
            row[field+"_lower"],row[field+"_upper"]=np.percentile(values[indices].mean(axis=1),[2.5,97.5])
        summary.append(row)
        print(n,alpha,row["variance_equivalent_positions"],*(round(row[k],3) for k in (
            "weighted_vs_all_pct","subset_vs_all_pct","weighted_vs_subset_pct",
            "weighted_vs_subset_pct_lower","weighted_vs_subset_pct_upper")))
write("sample_size_summary.csv",summary)
