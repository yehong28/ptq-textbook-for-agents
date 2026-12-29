"""Paired W3G32 fits on fixed token activations. See cached_fits.md for assumptions."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

from gptq_grid import factor, np, quantize

# Four equal-size token pools A1 A2 B1 B2. Select two as short windows.
ASSIGNMENTS = {"A short": (0, 1), "balanced": (0, 2), "B short": (2, 3)}
POWERS = {"token": 0., "sqrt": .5, "document": 1.}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def numeric(matrix, width):
    require(matrix.ndim == 2 and matrix.shape[1] == width and len(matrix) > 0,
            f"expected nonempty [n,{width}], got {matrix.shape}")
    require(matrix.dtype.kind == "f", "use real floating-point arrays")


def gram(x, width):
    """Mean uncentered second moment with bounded temporary activation memory."""
    numeric(x, width)
    result = np.zeros((width, width), dtype=np.float64)
    for start in range(0, len(x), 2048):
        batch = np.asarray(x[start:start + 2048], dtype=np.float64)
        require(np.isfinite(batch).all(), "nonfinite activation")
        result += batch.T @ batch
    require(np.isfinite(result).all() and np.trace(result) > 0, "degenerate activation pool")
    return result / len(x)


def split_pools(a, b, width, short):
    require(short > 0 and len(a) == len(b) and len(a) % (8 * short) == 0,
            "equal token counts per topic must be multiples of 8 × short window")
    half = len(a) // 2
    return [gram(x[s:s + half], width) for x in (a, b) for s in (0, half)]


def coefficients(assignment, rule):
    # A window of length L contributes L**(1-alpha) total mass.
    raw = np.array([1. if i in ASSIGNMENTS[assignment] else 4. for i in range(4)])
    c = raw ** (-POWERS[rule])
    return c / c.sum()


def loss(w, q, cov):
    e = w - q
    denom = np.sum((w @ cov) * w)
    require(denom > 0, "zero dense output energy")
    value = np.sum((e @ cov) * e) / denom
    require(np.isfinite(value) and value >= 0, "invalid validation error")
    return float(value)


def replay(w, tests, a, b, short, deploy):
    require(w.ndim == 2 and w.shape[1] and w.shape[1] % 128 == 0, "width must divide into blocks of 128")
    width = w.shape[1]
    numeric(w, width)
    require(np.isfinite(w).all(), "nonfinite weights")
    require(0 <= deploy <= 1, "deployment share must be in [0,1]")
    w = np.asarray(w, dtype=np.float64)
    parts = split_pools(a, b, width, short)
    reference = None
    for arrangement in ASSIGNMENTS:
        for rule in POWERS:
            c = coefficients(arrangement, rule)
            combined = sum(weight * part for weight, part in zip(c, parts))
            q, codes, _ = quantize(w, factor(combined), 32, 128, "static")
            la, lb = (loss(w, q, cov) for cov in tests)
            metrics = {"A": la, "B": lb, "balanced": (la + lb) / 2,
                       "deployment": deploy*la + (1-deploy)*lb}
            if reference is None:
                reference = codes.copy(), metrics
            if rule == "token":
                require(np.array_equal(reference[0], codes) and reference[1] == metrics,
                        "token-weight baseline changed across assignments")
            result = dict(assignment=arrangement, weighting=rule,
                          cal_tokens=len(a)+len(b), short_length=short, long_length=short*4,
                          fit_share_A=float(c[0]+c[1]), deployment_share_A=deploy,
                          changed_codes_pct=100*float(np.mean(reference[0] != codes)),
                          codes_sha256=sha256(codes.tobytes()).hexdigest())
            for name, value in metrics.items():
                base = reference[1][name]
                result[name+"_loss"] = value
                result[name+"_change_pct"] = 100*(value/base-1) if base else ""
            yield result


def load(path):
    # Uncompressed .npy files permit memory mapping and reject pickle objects.
    return np.load(path, mmap_mode="r", allow_pickle=False)


def directories(path):
    return sorted(d for d in path.iterdir() if d.is_dir() and not d.name.startswith("."))


def streams(folder):
    layers = directories(folder)
    require(layers, "cache has no layer directories")
    common = None
    for layer in layers:
        w = load(layer / "weight.npy")
        require(w.ndim == 2, "weight must be an output × input matrix")
        tests = [gram(load(layer / f"heldout_{s}.npy"), w.shape[1]) for s in ("a", "b")]
        parts = directories(layer)
        names = [d.name for d in parts]
        require(names and (common is None or names == common), "stream names must match across layers")
        common = names
        for folder in parts:
            yield layer.name, folder.name, w, tests, load(folder/"cal_a.npy"), load(folder/"cal_b.npy")


def fixture(short):
    # Three independent synthetic linear maps. Held-out vectors stay fixed across draws.
    width = 128
    for layer in range(3):
        rng = np.random.default_rng(19260 + layer)
        w = rng.standard_normal((32, width)) / np.sqrt(width)
        maps = [rng.standard_normal((10, width)) / np.sqrt(10) for _ in range(2)]

        def sample(n, transform):
            x = rng.standard_normal((n, width), dtype=np.float32)
            x += 2 * (rng.standard_normal((n, 10), dtype=np.float32) @ transform.astype(np.float32))
            return x

        tests = [gram(sample(4096, transform), width) for transform in maps]
        for stream in range(3):
            a, b = [sample(128 * short, transform) for transform in maps]
            yield f"synthetic{layer}", f"draw{stream}", w, tests, a, b


def run(source, short, deploy, mode):
    records = []
    for layer, stream, w, tests, a, b in source:
        for row in replay(w, tests, a, b, short, deploy):
            records.append(dict(source=mode, layer=layer, stream=stream, outputs=w.shape[0],
                                inputs=w.shape[1], **row))
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--cache", type=Path, help="folder containing layer subdirectories")
    group.add_argument("--demo", action="store_true", help="use fixed synthetic inputs")
    parser.add_argument("--short", type=int, default=512)
    parser.add_argument("--deployment-a", type=float, required=True, help="fraction of topic A in [0,1]")
    parser.add_argument("--out", type=Path, required=True, help="new CSV file")
    args = parser.parse_args()
    if args.out.exists() or args.short <= 0 or not 0 <= args.deployment_a <= 1:
        parser.error("use a fresh output file, positive short length and valid deployment fraction")
    source = fixture(args.short) if args.demo else streams(args.cache)
    records = run(source, args.short, args.deployment_a, "synthetic" if args.demo else "cache")
    with args.out.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(len(records), "layer fits written to", args.out)
    for arrangement in ASSIGNMENTS:
        for rule in ("sqrt", "document"):
            group = [r for r in records if r["assignment"] == arrangement and r["weighting"] == rule]
            means = []
            for key in ("A", "B", "balanced", "deployment"):
                values = [r[key+"_change_pct"] for r in group]
                means.append("undefined" if "" in values else f"{np.mean(values):+.3f}%")
            print(arrangement, rule, "A, B, balanced, deployment", *means)


if __name__ == "__main__":
    main()
