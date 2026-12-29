"""Test the dynamic GPTQ group fit on synthetic data, using only NumPy.

Run this file from any directory. No models, GPUs or code from the clones are loaded.
The matched control uses blocks as wide as a group. See README.md for hypotheses.
"""
import csv
import os
from pathlib import Path

for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[variable] = "1"

import numpy as np

OUT = Path(__file__).resolve().parent
D, ROWS, SEEDS = 256, 32, 32
BITS = 3


def fit(weights, maxcode):
    lo = np.minimum(weights.min(axis=1), 0)
    hi = np.maximum(weights.max(axis=1), 0)
    dead = (lo == 0) & (hi == 0)
    lo[dead], hi[dead] = -1, 1
    scale = (hi - lo) / maxcode
    return scale, np.rint(-lo / scale)


def factor(gram):
    h = gram.copy()
    h.flat[::len(h) + 1] += .01 * np.diag(h).mean()
    inv = np.linalg.solve(h, np.eye(len(h)))
    return np.linalg.cholesky((inv + inv.T) / 2).T


def quantize(w, upper, group, block, policy):
    """GPTQ's unpermuted, per-row asymmetric min/max path with aligned groups."""
    assert w.shape[1] % block == block % group == 0
    assert policy in {"block_start", "refreshed", "static"}
    maxcode = 2**BITS - 1
    work = w.copy()
    q = np.empty_like(w)
    codes = np.empty_like(w, dtype=np.uint8)
    scales = []
    for start in range(0, w.shape[1], block):
        stop = start + block
        local = work[:, start:stop].copy()
        errors = np.empty_like(local)
        for i in range(block):
            j = start + i
            if i % group == 0:
                if policy == "refreshed":
                    chunk = local[:, i:i+group]
                elif policy == "block_start":
                    chunk = work[:, j:j+group]
                else:
                    chunk = w[:, j:j+group]
                step, zero = fit(chunk, maxcode)
                scales.append(step)
            current = local[:, i]
            codes[:, j] = np.clip(np.rint(current / step) + zero, 0, maxcode)
            q[:, j] = (codes[:, j] - zero) * step
            errors[:, i] = (current - q[:, j]) / upper[j,j]
            local[:, i:] -= errors[:, i, None] * upper[j,j:stop]
        if stop < w.shape[1]:
            work[:, stop:] -= errors @ upper[start:stop,stop:]
    return q, codes, np.array(scales)


def verify():
    rng = np.random.default_rng(809)
    w = rng.standard_normal((3, D))
    # All policies reduce to the same independent nearest grid on a diagonal proxy.
    u = factor(np.eye(D))
    base = quantize(w, u, 32, 128, "block_start")
    for policy in ["refreshed", "static"]:
        for x,y in zip(base, quantize(w, u, 32, 128, policy)):
            np.testing.assert_allclose(x, y, rtol=0, atol=1e-13)
    x = rng.standard_normal((800, D))
    gram = x.T @ x / len(x)
    # Positive scaling of a Gram matrix must not change the integer codes here.
    for x,y in zip(quantize(w, factor(gram),32,128,"block_start"),
                   quantize(w, factor(5*gram),32,128,"block_start")):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-12)
    assert np.count_nonzero(quantize(np.zeros_like(w), u,32,128,"refreshed")[0]) == 0


def write(name, data):
    with (OUT/name).open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(data[0]))
        writer.writeheader()
        writer.writerows(data)


def run():
    verify()
    data = []
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        w = rng.standard_normal((ROWS, D)) / np.sqrt(D)
        a, b = [rng.standard_normal((12, D)) / np.sqrt(12) for _ in range(2)]
        # Short and long sequences have distinct covariances and the same expected
        # per-coordinate variance. All comparisons reuse their token vectors.
        def draw(length, mix):
            return (rng.standard_normal((length,D)) + 2*rng.standard_normal((length,12)) @ mix)/np.sqrt(5)
        short = draw(8*32, a)
        long = draw(8*128, b)
        tests = [draw(1024, a), draw(1024, b)]
        grams = [x.T @ x / len(x) for x in tests]
        def loss(q):
            e = w - q
            return np.array([np.sum((e @ g)*e)/np.sum((w @ g)*w) for g in grams])
        gs, gl = short.T @ short / len(short), long.T @ long / len(long)
        for weighting,alpha in [("token",.2),("sequence",.5)]:
            u = factor(alpha*gs + (1-alpha)*gl)
            for group in (32,128):
                ref_q, ref_c, ref_s = quantize(w,u,group,128,"block_start")
                fresh_q, fresh_c, fresh_s = quantize(w,u,group,128,"refreshed")
                small_q, small_c, _ = quantize(w,u,group,group,"block_start")
                frozen_q, frozen_c, _ = quantize(w,u,group,128,"static")
                frozen_small = quantize(w,u,group,group,"static")
                np.testing.assert_array_equal(small_c,fresh_c)
                np.testing.assert_allclose(small_q,fresh_q,rtol=0,atol=1e-12)
                np.testing.assert_array_equal(frozen_c,frozen_small[1])
                np.testing.assert_allclose(frozen_q,frozen_small[0],rtol=0,atol=1e-12)
                if group==128:
                    np.testing.assert_array_equal(ref_q,fresh_q)
                else:
                    np.testing.assert_allclose(ref_s[0],fresh_s[0],rtol=0,atol=0)
                base, fresh, static = loss(ref_q), loss(fresh_q), loss(frozen_q)
                data.append(dict(seed=seed,weighting=weighting,group=group,
                    code_fraction_changed=np.mean(ref_c!=fresh_c),
                    grid_fraction_changed=np.mean(abs(ref_s-fresh_s)>1e-12),
                    weight_fraction_changed=np.mean(abs(ref_q-fresh_q)>1e-12),
                    reference_short=base[0],reference_long=base[1],refreshed_short=fresh[0],
                    refreshed_long=fresh[1],static_short=static[0],static_long=static[1],
                    refresh_change_pct=100*(fresh.mean()/base.mean()-1)))
    write("paired.csv",data)
    out = []
    bootstrap = np.random.default_rng(64190).integers(SEEDS,size=(10000,SEEDS))
    for group in (32,128):
        for weighting in ("token","sequence"):
            part = [r for r in data if r["weighting"]==weighting and r["group"]==group]
            avg = lambda k: float(np.mean([r[k] for r in part]))
            vals = np.array([r["refresh_change_pct"] for r in part])
            low,high = np.percentile(vals[bootstrap].mean(axis=1),[2.5,97.5])
            out.append(dict(group=group,weighting=weighting,seeds=len(part),improved=int(sum(vals<0)),
                mean_changed_codes_pct=100*avg("code_fraction_changed"),
                mean_changed_grids_pct=100*avg("grid_fraction_changed"),
                mean_changed_weights_pct=100*avg("weight_fraction_changed"),
                reference_loss=(avg("reference_short")+avg("reference_long"))/2,
                refreshed_loss=(avg("refreshed_short")+avg("refreshed_long"))/2,
                static_loss=(avg("static_short")+avg("static_long"))/2,
                mean_paired_change_pct=float(vals.mean()),bootstrap_low_pct=low,bootstrap_high_pct=high))
    write("summary.csv",out)
    for row in out:
        print(row)


if __name__ == "__main__":
    run()
