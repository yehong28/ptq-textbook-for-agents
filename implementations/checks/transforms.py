"""Small deterministic controls for four calibration and transform walkthroughs.

Synthetic scalars exercise target selection, quantization grids, basis changes
and prefix statistics. They neither load released software or checkpoints nor
reproduce a learned rotation, floating-point kernel, timing or accuracy result.
"""

from collections import Counter
from math import ceil, exp, fsum, isclose, sqrt
from statistics import median_low


def check(label, actual, expected):
    if not isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-12):
        raise AssertionError(f"{label} expected {expected}, got {actual}")


def dot(x, y):
    if len(x) != len(y):
        raise ValueError("different vector lengths")
    return fsum(a * b for a, b in zip(x, y))


def check_brecq():
    def block(skip, residual):
        return max(0, skip + residual)

    target = block(3, 1)

    def losses(skip):
        return [(block(skip, residual) - target) ** 2 for residual in (1, 2)]

    compressed, original = losses(2), losses(3)
    for j in (0, 1):
        check(f"student input candidate {j}", compressed[j], 1 - j)
        check(f"teacher input candidate {j}", original[j], j)

    def weighted_errors(derivatives):
        return [sum((d * r) ** 2 for d, r in zip(derivatives, residual))
                for residual in ((1, 0), (0, 2))]

    plain, fisher = weighted_errors((1, 1)), weighted_errors((3, 1))
    check("plain loss difference", plain[0] - plain[1], -3)
    check("weighted loss difference", fisher[0] - fisher[1], 5)
    check("complete cache batches", 1023 // 32 * 32, 992)
    print(f"BRECQ  losses {compressed} vs {original}, plain {plain}, weighted {fisher}")


def check_rptq():
    bounds = (1, 8, 1, 8)

    def reconstruct(value, order):
        radius = max(bounds[i] for i in order[:2])
        step = (radius - (-radius)) / 16
        return step * min(7, max(-8, round(value / step)))

    order = (0, 2, 1, 3)
    before = reconstruct(0.375, range(4))
    after = reconstruct(0.375, order)
    high = reconstruct(1.0, order)
    check("unsorted narrow value", before, 0)
    check("sorted narrow value", after, 0.375)
    check("largest positive reconstruction", high, 0.875)
    q, k = (1, 2), (3, 5)
    check("paired gather", dot(q[::-1], k[::-1]), dot(q, k))
    check("single gather", dot(q, k[::-1]), 11)
    windows = 3 * (128 // 3)
    check("mixed calibration windows", windows, 126)
    print(f"RPTQ4LLM  {before:g} to {after:g}, upper {high:g}, windows {windows}/128")


def check_duquant():
    def mix(row):
        result = []
        for a, b in zip(row[::2], row[1::2]):
            result.extend(((a + b) / sqrt(2), (a - b) / sqrt(2)))
        return result

    x, w = (4, 0, 0, 0), (3, 2, 1, -1)
    first = mix(x)
    ranked = sorted(range(4), key=lambda j: -abs(first[j]))
    order = [ranked[j] for j in (0, 3, 1, 2)]

    def transform(row):
        first_pass = mix(row)
        return mix([first_pass[j] for j in order])

    output = transform(x)
    for j, entry in enumerate(output):
        check(f"distributed entry {j}", entry, 2)
    check("paired transform", dot(output, transform(w)), dot(x, w))
    check("missing weight transform", dot(output, w), 10)

    # One row improves the range criterion while its absolute peak grows.
    row = (1, -1)
    rotated = mix(row)
    span = max(rotated) - min(rotated)
    peak = max(map(abs, rotated))
    check("new range", span, sqrt(2))
    check("new peak", peak, sqrt(2))
    print(f"DuQuant  peak 4 to {max(output):g}, dot {dot(output, transform(w)):g}, "
          f"counterexample range 2 to {span:.6f} and peak 1 to {peak:.6f}")


def check_prefixquant():
    layers = (
        ((100, 65, 1, 1, 1), (100, 1, 1, 80, 1)),
        ((100, 1, 1, 1, 1), (100, 1, 1, 1, 1)),
    )
    ids = ((0, 7, 2, 3, 4), (0, 1, 2, 8, 4))
    means, events = [], Counter()
    for layer in layers:
        counts = []
        for row, tokens in zip(layer, ids):
            hits = [j for j, value in enumerate(row) if value / median_low(row) > 64]
            counts.append(len(hits))
            events.update(tokens[j] for j in hits if j != 0)
        means.append(sum(counts) / len(counts))
    count = ceil(max(means))
    prefix = [token for token, _ in events.most_common(count)] + [0]
    check("prefix count before BOS", count, 2)
    if prefix != [7, 8, 0]:
        raise AssertionError(f"unexpected token sequence {prefix}")

    def attention(logits, values):
        weights = list(map(exp, logits))
        return dot(weights, values) / fsum(weights)

    cached = attention((0, 0), (10, 2))
    check("with prefix", cached, 6)
    check("without prefix", attention((0,), (2,)), 2)
    forward, reverse = 0.99 * 1 + 0.01 * 100, 0.99 * 100 + 0.01 * 1
    check("forward statistic", forward, 1.99)
    check("reversed statistic", reverse, 99.01)
    print(f"PrefixQuant  IDs {prefix}, attention {cached:g}, EMA {forward:g} vs {reverse:g}")


if __name__ == "__main__":
    check_brecq()
    check_rptq()
    check_duquant()
    check_prefixquant()
