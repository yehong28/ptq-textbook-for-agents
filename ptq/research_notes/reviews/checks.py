"""Offline checks for the review ledger and small analytical counterexamples.

Run with Python 3.10+ from any directory. Only standard-library packages are used.
No model checkpoints, internet access or third-party software are required.
"""
import csv
import math
import re
import struct
from collections import Counter
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
PTQ = HERE.parents[1]


def read(p):
    with p.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    assert rows and all(None not in r and None not in r.values() for r in rows), p
    return rows


def ledger():
    rows = read(HERE / "reconciled.csv")
    stored = read(PTQ / "rejected_catalog.csv")
    first = (PTQ / "rejected_papers/00-quick-review-summaries.md").read_text(encoding="utf-8")
    second = (PTQ / "rejected_papers/01-quick-review-summaries-batch2.md").read_text(encoding="utf-8")
    from_catalog = {r["openreview_url"].rsplit("=", 1)[1]:r for r in stored}
    from_first = set(re.findall(r"forum\?id=([A-Za-z0-9]+)", first))
    assert len(from_first) == 8 and from_first < set(from_catalog)
    from_second = {}
    for line in second.splitlines():
        if re.match(r"^\| \d+ ", line):
            n, title, venue, scores, decision, issues = (x.strip() for x in line.strip("|").split("|"))
            forum = re.search(r"`([A-Za-z0-9]+)`", title).group(1)
            from_second[forum] = (n, scores.replace(" ", ""), decision, issues)
    assert len(from_second) == 17
    all_ids = set(from_catalog) | set(from_second)
    assert len(all_ids) == 26 == len(rows)
    assert {r["forum_id"] for r in rows} == all_ids
    catalog = {r["arxiv_id"]:r["paper_id"] for r in read(PTQ / "paper_catalog.csv")}
    discovery = {r["arxiv_id"]:r["paper_id"] for r in read(HERE.parent / "discovery/new_candidates.csv")}
    wave2 = {r["arxiv_id"]:r["paper_id"] for r in read(HERE.parent / "discovery/wave2/new_candidates.csv")}
    for r in rows:
        f = r["forum_id"]
        assert r["forum_url"] == "https://openreview.net/forum?id="+f
        assert (PTQ / r["summary_file"]).is_file()
        assert catalog.get(r["arxiv_id"], "") == r["catalog_join"]
        assert discovery.get(r["arxiv_id"], "") == r["discovery_join"]
        assert wave2.get(r["arxiv_id"], "") == r["discovery_wave2_join"]
        if f in from_second:
            assert from_second[f] == (r["summary_item"],r["ratings_snapshot"],r["decision_from_archive"],r["saved_objection"])
        elif f in from_first:
            seed = from_catalog[f]
            assert r["ratings_snapshot"] == seed["scores_current"].split(" (")[0]
            assert r["decision_from_archive"] == seed["decision"]
            assert r["saved_objection"] == seed["primary_rejection_reasons"]
        else:
            assert r["decision_from_archive"] == "unread" and not r["ratings_snapshot"]
        if r["confidence_snapshot"]:
            assert len(r["ratings_snapshot"].split(",")) == len(r["confidence_snapshot"].split(","))
    decisions=Counter(r["decision_from_archive"] for r in rows)
    assert decisions == {"Reject":23,"Withdrawn":2,"unread":1}
    print("Archive", dict(decisions))
    for key in ("publication_url","catalog_join","discovery_join","discovery_wave2_join",
                "manuscript_url","confidence_snapshot"):
        print(key,sum(bool(r[key]) for r in rows))
    print("Rating values",sum(len(r["ratings_snapshot"].split(",")) for r in rows if r["ratings_snapshot"]))


def dllmquant():
    rows=read(HERE / "DLLMQuant_averages.csv")
    assert Counter(r["table"] for r in rows) == {"1":18,"7":16}
    assert len({(r["table"],r["model"],r["series"]) for r in rows}) == len(rows)
    labels="truth arc hella wino piqa mmlu c_eval human_eval gsm8k".split()
    alerts=[]
    for row in rows:
        computed=mean(float(row[key]) for key in labels)
        delta=float(row["printed_avg"])-computed
        assert abs(computed-float(row["equal_weight_avg"]))<0.000006
        assert abs(delta-float(row["printed_minus_equal"]))<0.000006
        assert (abs(delta)>0.01) == (row["abs_difference_over_0_01"]=="yes")
        if abs(delta)>0.01:
            alerts.append((row["table"],row["model"],row["series"]))
    assert len(alerts)==4
    print("Published nine-task averages differing by over 0.01",alerts)
    rates=[(34.59,50.14,1.71),(35.55,60.43,1.70),(23.27,35.84,1.54)]
    print("Speedup mean, printed factors vs recalculated ratios",
          mean(p for fp,q,p in rates),round(mean(q/fp for fp,q,p in rates),5))


def storage():
    # PTQTP v1, Eq. 13. Two 2-bit slots per weight. Test every trit pair
    # using a synthetic row and append two binary16 coefficients per group.
    # This is a reference layout, independent of any released inference code.
    n,d=1024,4096
    planes=[((j%3)-1,((j//3)%3)-1) for j in range(d)]
    assert len(set(planes))==9
    indices=[(a+1)|((b+1)<<2) for a,b in planes]
    payload=bytes(lo|(hi<<4) for lo,hi in zip(indices[::2],indices[1::2]))
    decoded=[((v&3)-1,(v>>2)-1) for octet in payload for v in (octet&15,octet>>4)]
    assert planes==decoded
    for k in (d,128):
        assert d%k==0
        coeff=struct.pack("<ee",1.0,.25)*(d//k)
        assert list(struct.iter_unpack("<ee",coeff))==[(1.0,.25)]*(d//k)
        bits=4*n*d+(d//k)*2*n*16
        assert 8*len((payload+coeff)*n)==bits
        rate=bits/(n*d)
        print("PTQTP group size, logical bits/weight, MiB, compression",
              k,rate,bits/8/2**20,round(16/rate,5))
    print("Nominal two-trit state capacity, prior to metadata",math.log2(3**2))


def scale_fit():
    # For a single output row use X=[e1,e2], Delta=diag(0,0,1).
    # Multiplying a row by X selects its first two coordinates.
    w=(1.25,.75,1.25)
    q=(1.,1.,1.)
    delta_error=(0.,0.,w[2]-q[2])
    h=[x-y for x,y in zip(w,delta_error)]
    lam=.2
    alpha=(sum(x*y for x,y in zip(q,h))+lam)/(sum(x*x for x in q)+lam)
    residual=sum((x-alpha*y)**2 for x,y in zip(h,q))
    output=sum((x-alpha*y)**2 for x,y in zip(w[:2],q[:2]))
    assert alpha==1 and residual==output==.125
    print("Null-space fit, alpha / squared mismatch / output error",alpha,residual,output)


def grid_and_block():
    # Equal peak, mean, variance and kurtosis, but different quantization errors.
    # Mirror every positive magnitude to get a centered ten-entry row.
    a=(1,2,11,13,49)
    b=(1,7,7,14,49)
    step=7
    assert max(a)==max(b)==7*step
    for power in (2,4):
        assert sum(x**power for x in a)==sum(x**power for x in b)
    # In FlatQuant v4 Fig. 1 each channel's magnitude is its Frobenius norm.
    # Stack all cyclic shifts. Every column has exactly the row's multiset.
    errors=[]
    for vals in (a,b):
        row=vals+tuple(-x for x in vals)
        matrix=[row[i:]+row[:i] for i in range(len(row))]
        assert mean(row)==0 and all(max(map(abs,r))==49 for r in matrix)
        norms=[math.sqrt(sum(x*x for x in col)) for col in zip(*matrix)]
        assert all(d==math.sqrt(2*sum(x*x for x in a)) for d in norms)
        target=math.sqrt(mean(d*d for d in norms))
        flatness=math.sqrt(sum((d-target)**2 for d in norms))
        assert flatness<1e-12
        errors.append(mean((x-step*round(x/step))**2 for r in matrix for x in r))
        print("FlatQuant channel length / distance to uniform",norms[0],flatness)
    assert errors==[3,.2]
    print("Matched moments, distinct 4-bit grid MSE",errors)
    # Local errors, then propagated by a fixed downstream linear map.
    vectors=[(.1,0.),(0.,.2)]
    local=[sum(x*x for x in e) for e in vectors]
    downstream=[(10*x)**2+y*y for x,y in vectors]
    assert local[0]<local[1] and downstream[0]>downstream[1]
    print("Block ordering reversal",local,downstream)


if __name__=="__main__":
    ledger()
    dllmquant()
    storage()
    scale_fit()
    grid_and_block()
