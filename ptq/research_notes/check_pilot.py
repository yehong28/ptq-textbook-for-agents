"""Read-only, independent check of research_opportunities/pilot/*.csv.

Run with Python 3 and NumPy. Never imports a local project or the pilot.
Uses the pilot's documented draws and bootstrap seeds. Independently applies
full-tail compensation, scores token outputs and recomputes both summaries.
"""
import csv
from itertools import product
import os
from pathlib import Path

if __name__ == "__main__":
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"

import numpy as np

PILOT = Path(__file__).resolve().parents[1] / "research_opportunities" / "pilot"
SEEDS = range(32)
SIZES = (32, 128)
POLICIES = ("token", "sequence")
FITS = ("reference", "refreshed", "static")
DOMAINS = ("short", "long")


def read_csv(filename, keys):
    data = {}
    with (PILOT / filename).open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            key = tuple(row.pop(k) for k in keys)
            if key in data:
                raise ValueError(f"{filename}: duplicate key {key}")
            data[key] = {k: float(v) for k, v in row.items()}
    return data


def check_row(table, key, expected):
    key = tuple(map(str, key))
    row = table.pop(key)
    if row.keys() != expected.keys():
        raise ValueError(f"{key}: unexpected columns {row.keys() ^ expected.keys()}")
    for name, value in expected.items():
        np.testing.assert_allclose(row[name], value, rtol=0, atol=1e-10,
                                   err_msg=f"{key} {name}")
    return row


def draw_inputs(seed):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((32, 256)) / 16
    loadings = rng.standard_normal((2, 12, 256)) / np.sqrt(12)

    def sample(n, i):
        noise = rng.standard_normal((n, 256))
        factors = rng.standard_normal((n, 12))
        return (noise + (2 * factors) @ loadings[i]) / np.sqrt(5)

    return w, sample(256, 0), sample(1024, 1), [sample(1024, i) for i in range(2)]


def inverse_factor(gram):
    """Reverse Cholesky gives G = R R^T with upper R. Then U = R^-1."""
    n = len(gram)
    g = gram + np.eye(n) * np.trace(gram) * 0.01 / n
    r = np.linalg.cholesky(g[::-1, ::-1])[::-1, ::-1]
    u = np.linalg.solve(r, np.eye(n))
    np.testing.assert_allclose(u @ g @ u.T, np.eye(n), rtol=0, atol=1e-12)
    return u


def sweep(w, u, g, fit):
    """Each chosen scalar immediately updates every remaining column.

    Snapshot every 128 columns only for the reference grid. A static grid
    always sees the original weights. The refreshed grid sees the full update.
    """
    v = w.copy()
    codes, decoded, scales = [], [], []
    for j in range(w.shape[1]):
        if j % 128 == 0:
            snapshot = v.copy()
        if j % g == 0:
            source = {"reference": snapshot, "refreshed": v, "static": w}[fit]
            block = source[:, j:j + g]
            lo = np.minimum(0, block.min(axis=1))
            hi = np.maximum(0, block.max(axis=1))
            # The continuous Gaussian draws have no dead rows or features.
            if np.any(hi == lo):
                raise ValueError("Unexpected all-zero row in this simulation")
            scale = (hi - lo) / 7
            zero = np.rint(-lo / scale)
            scales.append(scale)
        code = np.clip(np.rint(v[:, j] / scale) + zero, 0, 7)
        q = (code - zero) * scale
        codes.append(code)
        decoded.append(q)
        v[:, j + 1:] -= np.outer(v[:, j] - q, u[j, j + 1:] / u[j, j])
    return np.array(codes).T, np.array(decoded).T, np.array(scales)


def check_draws():
    pairs = read_csv("paired.csv", ("seed", "group", "weighting"))
    runs = {(g, p): [] for g, p in product(SIZES, POLICIES)}
    errors = []
    for seed in SEEDS:
        w, short, long, tests = draw_inputs(seed)
        dense_norms = [np.linalg.norm(t @ w.T) ** 2 for t in tests]
        for policy in POLICIES:
            # Equal document weights give a short-sequence token four times
            # the weight of a long-sequence token. Global normalization cancels.
            k = 4 if policy == "sequence" else 1
            u = inverse_factor(k * (short.T @ short) + long.T @ long)
            for g in SIZES:
                out = {fit: sweep(w, u, g, fit) for fit in FITS}
                values = {}
                for fit, (_, q, _) in out.items():
                    for domain, x, denominator in zip(DOMAINS, tests, dense_norms):
                        values[f"{fit}_{domain}"] = np.linalg.norm(x @ (q - w).T) ** 2 / denominator
                for name, a, b in zip(("code", "weight", "grid"), out["reference"], out["refreshed"]):
                    values[name + "_fraction_changed"] = (np.abs(a - b) > 1e-12).mean()
                base = values["reference_short"] + values["reference_long"]
                fresh = values["refreshed_short"] + values["refreshed_long"]
                values["refresh_change_pct"] = 100 * (fresh - base) / base
                row = check_row(pairs, (seed, g, policy), values)
                for fit, domain in product(FITS, DOMAINS):
                    field = f"{fit}_{domain}"
                    errors.append(abs(row[field] - values[field]))
                runs[g, policy].append(values)
    if pairs:
        raise ValueError("Unexpected runs in paired.csv")
    print(f"{len(errors)} domain losses, largest absolute difference {max(errors):.3g}")
    return {key: {k: np.array([r[k] for r in rs]) for k in rs[0]} for key, rs in runs.items()}


def bootstrap_weights(seed):
    """Count occurrences of each whole seed in each paired resample."""
    rng = np.random.default_rng(seed)
    ids = rng.choice(len(SEEDS), size=(10000, len(SEEDS)))
    return np.array([np.bincount(row, minlength=len(SEEDS)) for row in ids]) / len(SEEDS)


def check_summaries(runs):
    summary = read_csv("summary.csv", ("group", "weighting"))
    weights = bootstrap_weights(64190)
    for key, values in runs.items():
        change = values["refresh_change_pct"]
        low, high = np.quantile(weights @ change, [0.025, 0.975])
        row = dict(seeds=len(change), improved=np.count_nonzero(change < 0),
                   mean_paired_change_pct=change.mean(),
                   bootstrap_low_pct=low, bootstrap_high_pct=high)
        for measure in ("weight", "code", "grid"):
            row[f"mean_changed_{measure}s_pct"] = 100 * values[measure + "_fraction_changed"].mean()
        for fit in FITS:
            row[fit + "_loss"] = np.mean([values[f"{fit}_{d}"] for d in DOMAINS])
        check_row(summary, key, row)

    weighting = read_csv("weighting.csv", ("group", "fit"))
    weights = bootstrap_weights(9139)
    for g, fit in product(SIZES, FITS):
        token, sequence = [np.vstack([runs[g, p][f"{fit}_{d}"] for d in DOMAINS]) for p in POLICIES]
        ds, dl = sequence - token
        crossing = dl.mean() / (dl - ds).mean()
        draws = (weights @ dl) / (weights @ (dl - ds))
        low, high = np.quantile(draws, [0.025, 0.975])
        row = dict(paired_seeds=len(SEEDS), break_even_short_share=crossing,
                   bootstrap_low=low, bootstrap_high=high)
        for name, p in (("short", 1), ("long", 0), ("balanced", 0.5), ("token_mix", 0.2)):
            delta = p * ds + (1 - p) * dl
            base = p * token[0] + (1 - p) * token[1]
            row[name + "_change_pct"] = 100 * (delta / base).mean()
            row[name + "_wins"] = np.count_nonzero(delta < 0)
        check_row(weighting, (g, fit), row)
    if summary or weighting:
        raise ValueError("Unexpected rows in summary or weighting CSV")
    print("Verified all fields in 128 paired rows, 4 grid summaries and 6 weighting summaries.")


if __name__ == "__main__":
    check_summaries(check_draws())
