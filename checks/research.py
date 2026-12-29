"""Constructed examples and arithmetic checks for the research judgment chapter."""
from itertools import combinations, product as cartesian_product
from fractions import Fraction
from math import exp, isclose, log1p, sqrt
from statistics import mean

def ranking(x):
    return sorted(range(len(x)), key=x.__getitem__, reverse=True)


def run():
    # AdaSC-Muon, Appendix D and the authors' Table R15. Hidden matrices only.
    # Every three steps, both FP32 bases are distributed to each worker.
    dims = [(768,768)]*48 + [(3072,768)]*24
    mib, r, period = 2**20, 691, 3
    dense = 4*sum(m*n for m,n in dims)/mib
    bases = 4*r*sum(m+n for m,n in dims)/period/mib
    core = 4*len(dims)*r*r/mib
    old = 2*115*sum(m+n+1 for m,n in dims)/mib + dense
    up = (42799680 + (period-1)*17388936)/period/mib
    used, revised = up+bases+dense, up+bases+core
    assert [round(x,1) for x in (old,used,revised)] == [360.4,494.4,301.6]
    assert [round(100*(x/old-1),1) for x in (used,revised)] == [37.2,-16.3]

    # H-Scale, Appendix D, Table 12. Use the displayed rounded vectors.
    # The authors' full-output illustration and the deployed score differ.
    x = [(0.6, 1.4, 1.5, 2.0), (2.0, 1.0, 0.7, 1.0)]
    weight = (-3.750, -1.740, 4.320, 4.880)
    reconstructions = [
        (-3.253, -1.627, 4.880, 4.880),
        (-3.204, -1.602, 4.805, 4.805),
        (-3.579, -1.789, 3.579, 5.368),
    ]
    def objectives(rounded):
        delta = [a-b for a,b in zip(weight,rounded)]
        products = [[v*e for v,e in zip(row,delta)] for row in x]
        return (sum(e*e for e in delta),
                sum(p*p for row in products for p in row),
                sum(sum(row)**2 for row in products))
    scores = list(zip(*(objectives(q) for q in reconstructions)))
    assert [v.index(min(v)) for v in scores] == [1,0,2]
    print("H-Scale, weight, diagonal and full errors",scores)
    uniform = [72.98,72.29,53.33,58.49,45.75]
    guided = [72.76,72.08,55.83,58.21,46.16]
    changes = [a-b for a,b in zip(guided,uniform)]
    assert isclose(mean(changes),0.44) and isclose(mean(changes[:2]+changes[3:]),-0.075)

    # GEMQ and QMapAnything, reviewer-requested controls.
    assert isclose((23.12-12.89)-(23.84-19.48),5.87)
    assert isclose((93.60-91.14)-(88.67-87.63),1.42)

    # MoTE Tables 2–3, 3B. Match the five shared tasks before computing changes.
    # Columns are MMMU, MMB, Seed 2+, AI2D, DocVQA. Inputs are rounded by the authors.
    base = mean([42.3, 75.4, 56.2, 73.5, 60.1])
    base_ptq = mean([37.7, 69.7, 52.2, 67.5, 56.8])
    mote = mean([43.4, 74.5, 57.5, 73.9, 61.3])
    mote_ptq = mean([42.8, 71.9, 56.9, 73.0, 60.9])
    initial = mote - base
    difference_in_losses = (base - base_ptq) - (mote - mote_ptq)
    assert isclose(initial, 0.62) and isclose(difference_in_losses, 3.70)
    assert isclose(mote_ptq - base_ptq, 4.32)
    print(f"MoTE, common tasks: {initial:.2f} + {difference_in_losses:.2f} = {mote_ptq-base_ptq:.2f}")

    # TRAQ, Eq. 13. One candidate evaluated in isolation, dynamic per-token grid.
    def restored(anchor):
        values = [3.0, -1.25, 0.1875]
        z = [h/s for h,s in zip(values,anchor)]
        step = max(map(abs,z)) / 127
        codes = [round(v/step) for v in z]
        return mean(map(abs,z)), codes, [c*step*s for c,s in zip(codes,anchor)]
    a,b = restored([1,2,3]), restored([2,4,6])
    assert isclose(a[0],2*b[0]) and a[1:] == b[1:]
    assert a[2] != [3.0,-1.25,0.1875]
    print("TRAQ anchor costs",a[0],b[0],"identical decoded output",a[2])

    # ByteKV, XwhC9X5Nki. Same nominal budget and precision on this path.
    native_steps = (90.50,90.14,34.44,33.22)
    assert [round(b-a,2) for a,b in zip(native_steps,native_steps[1:])]==[-.36,-55.70,-1.22]
    assert isclose(86.97-79.86,7.11) and isclose(90.50-86.97,3.53)
    # TempoQuant j6cuMoxDzc. Subtraction versus addition.
    assert isclose(50.88-36.52,14.36) and isclose(50.88-52.06,-1.18)

    # G²PTQ Eqs. 48–56, H = I, alpha = 1. Calculate before sharing.
    g = [.1,1.]
    budgets = [abs(grad*d + d*d/2) for grad,d in zip(g,[0.,.1])]
    free = [g[1]**2,g[0]**2]
    beta = [1-sqrt(max(1-2*b/c,0)) for b,c in zip(budgets,free)]
    assert beta == [0,1]
    assert all(c*t*(1-t/2)<=b for c,t,b in zip(free,beta,budgets))
    t = mean(beta)
    shared = free[0]*t*(1-t/2)
    assert isclose(shared,.375) and shared>budgets[0]
    # ARSO Eq. 11 versus eliminating the suffix first, fixed (1,1) code.
    assert isclose((1-.8**2)/(2-.8**2),.36/1.36)
    assert isclose((64.920-18.736)/(64.920-17.092),.966,abs_tol=.0005)

    # Elucidating FP4 training. Negative scores in preprint Tables 4 and 8.
    pairs = [(3.620,1.5,-.057),(3.608,2,-.069),(3.586,1.5,-.043)]
    reference = 3.487
    gains = [(reference-loss)/reference for loss,_,_ in pairs]
    published = [score for _,_,score in pairs]
    computed = [g/(1+points) for g,(_,points,_) in zip(gains,pairs)]
    assert [round(v,4) for v in computed[:2]]==[-.0153,-.0116]
    assert computed[0]<computed[1] and published[0]>published[1]
    assert [round(g*c,3) for g,(_,c,_) in zip(gains,pairs)]==published
    assert 1/(1+exp(0))==.5

    # Q-RoR Figure 2. Helpful vs mismatched, relative to no message.
    assert isclose(7.6-(-2.7),10.3) and isclose(3.0-(-1.7),4.7)
    assert [round(100*k/427,1) for k in (283,282,285)]==[66.3,66.0,66.7]
    assert [round(100*k/164,1) for k in (135,136)]==[82.3,82.9]

    # OptQuant, fixed grid and changing direction. Reply W6eixYhU8p.
    near, other = (.49,.49), (.49,-.51)
    for residual,raw,output in [(near,.4802,.9604),(other,.5002,.0004)]:
        assert isclose(sum(e*e for e in residual),raw)
        assert isclose(sum(residual)**2,output)
    assert .057*.33**2 > .05**2
    for before,after,gain in [(6.06,5.82,.24),(5.80,5.70,.10),(5.79,5.69,.10)]:
        assert isclose(before-after,gain)

    # Hardware-aware allocation, reply NKrkwhbdvX. Same policy across lengths.
    achieved = [14,13.7,13.25,13.2,12.6,12.1,11.6,11,10.8,9.9,13.77,13.53,13,12.9,12.3]
    target = [14.4,14.2,13.7,13.6,13,12.3,11.9,11.2,11,10.1,14.27,14,13.4,13.35,12.7]
    gaps = [100*(1-a/b) for a,b in zip(achieved,target)]
    assert len(gaps)==15 and sum(g>3 for g in gaps)==7
    assert [round(f(gaps),1) for f in (min,max)]==[1.6,3.5]

    # Phi-3 Mini, Accuracy Is Not Enough, Tables 7 and 9.
    def unique_count(rate,n):
        matches = [k for k in range(n+1) if abs(k/n-rate) < .0005]
        assert len(matches)==1
        return matches[0]
    assert 338-213+49 == 174
    joint = [unique_count(rate,n) for rate,n in [(.343,338),(.448,174)]]
    assert joint == [116,78]
    assert [round(100*k/3150,2) for k in joint] == [3.68,2.48]

    # Fragility-aware routing, within-request weighting and matched prefill.
    for weights in ([20,20,20], [3,1,4]):
        costs = [2,3,5]
        cov = mean((w-mean(weights))*(x-mean(costs)) for w,x in zip(weights,costs))
        weighted = mean(w*x for w,x in zip(weights,costs))/mean(weights)
        assert isclose(weighted,mean(costs)+cov/mean(weights))
        assert (weighted==mean(costs)) == (max(weights)==min(weights))
    assert [round(100*(b/a-1),1) for a,b in [(.00465902,.00421480),
            (.00258213,.00265621),(.00258213,.00259173)]] == [-9.5,2.9,.4]
    assert round(100*(4644.8/4119.3-1),1) == 12.8

    # QKernelBench section 2. Mimic binary32 rounding for these inputs.
    from struct import pack, unpack
    def f32(x):
        return unpack("f", pack("f", x))[0]
    def codes(scale,reciprocal):
        return [round(f32(x*f32(1/scale) if reciprocal else x/scale)) for x in (.5,1.5,127)]
    for reciprocal in [False,True]:
        assert codes(1.,reciprocal)==[0,2,127]
        assert codes(1.+2**-23,reciprocal)==[0,1,127]

    # Each tuple is baseline, first change, second change, both (in points).
    def interaction(values):
        base, first, second, both = values
        return (both-second) - (first-base)
    # Signed effects have different meanings across experiments.
    experiments = [
        ("MARS, 300M macro scale and rounding, Figure 3a", (6.88,8.54,6.47,5.12), -3.01),
        ("MARS, 7B rotation and macro scale, Table 4", (29.0,36.9,37.7,39.0), -6.6),

        ("SpinQuant, Mistral W4A4KV4, Table 2", (51.5,52.4,52.4,68.6), 15.3),
        ("TRAQ, Qwen W4A8 OCR, Table 2", (68.6,77.5,76.9,80.2), -5.6),
        ("One Token, RTN Llama, Table 15", (56.5,54.3,52.8,13.9), -36.7),
        ("OScaR, WorldSense, Table 12", (39.62,41.51,35.22,42.77), 5.66),
        ("OScaR, LongBench-E, hi33Jin7zy", (47.66,48.33,47.84,48.45), -.06),
        ("BTT, Dream HumanEval, Table 3", (37.8,41.46,43.9,32.93), -14.63),
        ("BTT, Dream MBPP, Table 3", (43.8,49.4,44.2,47.8), -2.0),
        ("CLIP, early exits and trained CLS, 7NXRHji0Cu", (57.38,60.86,62.32,63.13), -2.67),
        ("G²PTQ, 0.6B W2", (30.81,32.19,30.78,32.93), .77),
        ("G²PTQ, 0.6B W3", (38.61,39.15,38.97,39.83), .32),
        ("G²PTQ, 0.6B W4", (45.06,46.28,45.31,45.80), -.73),
        ("G²PTQ, 0.8B W2", (31.62,32.81,31.58,33.70), .93),
        ("G²PTQ, 0.8B W3", (43.52,44.15,44.11,44.47), -.27),
        ("G²PTQ, 0.8B W4", (50.05,50.18,49.77,50.69), .79),
    ]
    for label,values,expected in experiments:
        assert isclose(interaction(values),expected)
        print(label, "difference of conditional effects", round(interaction(values),2))

    # Qwen2-Audio Table 3. Units are extra correct clips per actor of 32.
    speaker6 = [-1,-3,-2,-2,-1,-1,-1,-4,0,1,2,-4,-1,0,-1,-1]
    speaker7 = [-1,0,0,0,0,0,1,-2,-1,1,0,-3,-1,0,0,0]
    def sign_flip_p(gains):
        from itertools import product
        tail = sum(abs(sum(x*s for x,s in zip(gains,signs))) >= abs(sum(gains))
                   for signs in cartesian_product((-1,1),repeat=len(gains)))
        return tail/(2**len(gains))
    for gains,net,pvalue in [(speaker6,-19,0.0148),(speaker7,-6,0.2656)]:
        assert sum(gains)==net and round(sign_flip_p(gains),4)==pvalue
        print("Actor sign flips",sum(gains),sign_flip_p(gains))
    assert [sum(x<0 for x in speaker7),speaker7.count(0),sum(x>0 for x in speaker7)]==[5,9,2]
    # Rebuttal PSDpkkeIrU, 24 actors. Confusion matrix diagonals.
    fp = [92,0,36,71,85,67,94,91]
    s6 = [93,0,36,57,89,57,93,88]
    f7 = [92,0,51,75,85,70,94,92]
    assert [sum(row) for row in (fp,s6,f7)] == [536,513,559]

    # PrismQ: Table 9 vs Table 13, W4A4. Then compare reported oracle
    # gap closure in R2, grouped by seed and budget.
    pq = (76.99,71.17,42.41,73.28,66.06)
    qe = (75.73,50.63,37.80,69.10,62.12)
    assert isclose((pq[1]-qe[1])/5,4.108)
    assert isclose(mean(pq)-mean(qe),6.906)
    assert isclose(round(mean(pq),2)-round(mean(qe),2),6.90)
    power = [84.44,84.38,84.74,86.18,85.16,87.44]
    product = [85.29,87.14,87.85,91.81,90.07,89.89]
    differences = [a-b for a,b in zip(product,power)]
    assert isclose(min(differences),0.85) and isclose(max(differences),5.63)
    print("PrismQ gap closure advantage, points",[round(x,2) for x in differences])

    # To FP8 and Back Again, Eqs. 1-2. Two classes with equal logits.
    def logit_alarm(offset):
        radius = 0.0005*(abs(offset)+1)
        base = log1p(exp(offset-offset))
        worst = log1p(exp(2*radius))
        return base, 100*(worst-base)/(1+base)
    a0,a100 = logit_alarm(0),logit_alarm(100)
    assert a0[0] == a100[0] and a100[1] > 100*a0[1]
    print("Same class probabilities, different sharpness",a0[1],a100[1])

    # PICO, 50% sparsity. Half-width payload and one mandatory mask bit.
    ceiling = lambda bits: 0.5 - 1 / bits
    assert isclose(ceiling(8)-ceiling(3), 5/24)
    assert 0.0416 < ceiling(3) and 0.2629 < ceiling(8)

    # Disaggregated Quantization, Tables 5 and 8. Recover counts from the
    # printed percentages only if unique given the actual benchmark size.
    def item_count(percent, n):
        matches = [k for k in range(n+1) if round(100*k/n,2) == percent]
        assert len(matches)==1
        return matches[0]
    old, new, capped = [item_count(v,1730) for v in (24.39,59.65,24.57)]
    assert (old,new,capped) == (422,1032,425)
    assert new-old-capped == 185
    print("Net gain outside originally capped responses, at least",new-old-capped)

    # SAGE replies 8AAivcZG6z and CX2s31IFXU report different denominators.
    rates = (65.37, 56.12, 63.28, 55.52, 64.18)
    assert [item_count(v,335) for v in rates] == [219,188,212,186,215]
    assert set(rates) & {round(100*k/617,2) for k in range(618)} == {64.18}
    assert isclose((54.35-52.08)-(60.83-59.86),1.30)
    assert isclose(9.367-9.052,0.315)
    assert isclose(sum((6.563,0.329,0.021,8.108,0.278,0.250)),15.549)

    # Cross-cycle pairs. Units of comparison work and profiling time.
    assert 2_120_000 < 100/(0.0047/100) < 2_130_000
    assert 21_200 < 100/(0.47/100) < 21_300
    configurations = (80 * 81 // 2) * 29
    assert configurations == 93960
    assert round(2.6 * 3600 * 1000 / (configurations * 640),3) == 0.156

    # A large contribution exactly represented at low precision, and a smaller one lost.
    full = (10.0, 0.4)
    low = (10.0, 0.0)
    damage_from_deletion = [v**2 for v in full]
    benefit_from_upgrade = [(v-q)**2 for v,q in zip(full,low)]
    assert ranking(damage_from_deletion)[0] == 0
    assert ranking(benefit_from_upgrade)[0] == 1
    print("Removal and upgrade disagree:", damage_from_deletion, benefit_from_upgrade)

    # A per-head factor leaves within-head choices fixed. It can affect a shared pool.
    scores = [[4, 2], [3, 1]]
    scaled = [[s*w for s in row] for row,w in zip(scores, [1, 6])]
    assert list(map(ranking,scores)) == list(map(ranking,scaled))
    assert ranking(sum(scores,[]))[:2] != ranking(sum(scaled,[]))[:2]
    print("Shared top two:", ranking(sum(scores,[]))[:2], "->", ranking(sum(scaled,[]))[:2])

    # DAMP Eq. 15. A shared factor before temporal averaging can change ranks.
    w = [1.1,2]
    errors = [[4,0],[0,3]]
    def retained_risk(row):
        risk = mean(a*b for a,b in zip(w,row))
        cov = mean((a-mean(w))*(b-mean(row)) for a,b in zip(w,row))
        assert isclose(risk,mean(w)*mean(row)+cov)
        return risk
    assert ranking(list(map(mean,errors))) == [0,1]
    assert list(map(retained_risk,errors)) == [2.2,3.0]
    assert (16*16 + 112*(8+32/32))/128 == 9.875

    # Selected corrections can be redundant. Two edits at fixed support.
    edits = (0.9, 0.85, 0.1, 0.15)
    def loss(selection):
        return (1 - sum(edits[i] for i in selection))**2
    pairs = list(combinations(range(4),2))
    selected = min(pairs, key=lambda pair: sum(loss([i]) for i in pair))
    best = min(pairs,key=loss)
    predicted = sum(loss([i]) for i in selected)-loss([])
    assert selected == (0,1) and predicted < 0 and isclose(loss(selected),0.5625)
    assert isclose(loss(best),0,abs_tol=1e-12)
    print("Adding the two best isolated changes predicts",round(predicted,4),
          "vs actual",loss(selected),"and best same-cost pair",loss(best))

    # A shared magnitude is invisible to conditional mean prediction.
    points = [(s*r,t*r) for r in (1,2) for s in (-1,1) for t in (-1,1)]
    for source,target in [(0,1),(1,0)]:
        for power in (1,2):
            sample = [(p[source],p[target]**power) for p in points]
            center = mean(y for x,y in sample)
            predictions = {x:mean(b for a,b in sample if x==a) for x,_ in sample}
            residual = sum((y-predictions[x])**2 for x,y in sample)
            total = sum((y-center)**2 for x,y in sample)
            assert 1-residual/total == power-1
    print("Best R² in either direction is zero for signed values and one for squares")

    # Equal-step sums with duplicated coefficients. A segment flag changes the decoder.
    sums = {a+b for a,b in cartesian_product(range(4), repeat=2)}
    assert sums == set(range(7))
    assert {a + 4*flag for a,flag in cartesian_product(range(4),range(2))} == set(range(8))

    # Generalization gap of a decoder that sees only a constant latent.
    half = Fraction(1,2)
    for n in range(1,9):
        gaps = []
        for data in cartesian_product((0,1),repeat=n):
            def gap(d):
                return mean((d-x)**2 for x in (0,1)) - mean((d-x)**2 for x in data)
            assert gap(half) == 0
            gaps.append(gap(Fraction(sum(data),n)))
        assert mean(gaps) == half/n

    # Unbiased cached partition, biased normalized attention mass.
    partitions = (half,3*half)
    assert mean(partitions) == 1
    mass = mean(x/(1+x) for x in partitions)
    assert mass == Fraction(7,15) < half
    print('Code sums',len(sums),'decoder gaps checked through n = 8, attention mass',mass)

    # Only the top two ranks disagree. Regret can remain large.
    true = [100,70] + list(range(18,0,-1))
    predicted = [70,100]+true[2:]
    a,b = ranking(true),ranking(predicted)
    n = len(a)
    rho = 1-6*sum((a.index(i)-b.index(i))**2 for i in a)/(n*(n*n-1))
    regret = true[a[0]]-true[b[0]]
    assert rho>0.998 and regret==30
    print("Rank correlation",round(rho,5),"and regret",regret)


if __name__ == "__main__":
    run()
