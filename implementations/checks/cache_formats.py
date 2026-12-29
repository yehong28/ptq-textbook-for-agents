"""Independent arithmetic probes for four KV-cache source walkthroughs.

Use standard Python 3.10+ with assertions enabled. The synthetic data test
identities, ordering and counterexamples, without importing a model, kernel
or repository module. The reduced formats cover the chosen inputs only.
No timing, training outcome, GPU behavior or end-to-end quality is inferred.
"""

from math import atan2, cos, floor, hypot, isclose, pi, sin, tau
from struct import pack, unpack


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def half(x):
    return unpack("<e", pack("<e", x))[0]


def check_skvq() -> None:
    """Test repeated positions in one CUDA thread and the V1.5 allocation."""
    # After the old window head is converted, the current query reads slot 6.
    window, converted = list(range(6, 134)), []
    for position in (134, 135):
        converted.append(window.pop(0))
        window.append(position)
        assert list(range(1, 6)) + converted + window == list(range(1, position + 1))
        assert len(window) == 128 and converted[-1] == position - 128

    # Two equal values at group offsets 0 and 128. Extrema are 0 and 3.
    group = [half(1.39), 0.0, 3.0] + [1.0] * 125 + [half(1.39)]
    assert len(group) == 129
    original = half(half(max(group) * half(0.92)) / 3)
    assert 0.5 <= original < 1
    # Within this binade E4M3 has spacing 1/16.
    stored = round(original * 16) / 16
    assert stored == 0.9375
    first = round(half(group[0] / original)) * stored
    reused = round(half(group[128] / stored)) * stored
    independent = round(half(group[128] / original)) * stored
    assert (first, reused, independent) == (1.875, 0.9375, 1.875)
    per_byte = 8 / 1.5
    allocated = int((128 + per_byte - 1) / per_byte)
    required = (128 + 3) // 4
    assert (allocated, required) == (24, 32)
    print(f"SKVQ  repeated inputs {first} / {reused}, V1.5 bytes {allocated} vs {required}")


def check_zipcache() -> None:
    """Reverse a ranking with the same probes, then round-trip quarter packing."""
    n = 20
    queries = [9, 19]
    scores = [[0.0] * n for _ in queries]
    scores[0][0:2] = [0.1, 0.9]
    scores[1][0:2] = [0.2, 0.76]
    scores[1][18] = 0.04
    for q, row in zip(queries, scores, strict=True):
        assert isclose(sum(row), 1.0) and not any(row[q + 1:])
    columns = [0, 18]
    totals = [sum(row[c] for row in scores) for c in columns]
    full = [v / (n - c) for c, v in zip(columns, totals, strict=True)]
    sampled = [v / sum(q >= c for q in queries) for c, v in zip(columns, totals, strict=True)]
    assert full[0] < full[1] and sampled[0] > sampled[1]
    assert all(isclose(a, b) for a, b in zip(full + sampled, [0.015, 0.02, 0.15, 0.04], strict=True))
    codes = [0, 1, 2, 3, 3, 2, 1, 0]
    stride = len(codes) // 4
    packed = [sum(codes[i + j * stride] << (2 * j) for j in range(4)) for i in range(stride)]
    assert packed == [120, 45]
    assert [(byte >> (2 * j)) & 3 for j in range(4) for byte in packed] == codes
    print(f"ZipCache  full denominator favors 18, probe count favors 0, bytes {packed}")


def check_polarquant() -> None:
    """Compare a split-half explicit reconstruction with the lookup product."""
    def encode(x, lo, hi):
        return min(15, max(0, floor((x - lo) * 16 / (hi - lo))))

    def decode(code, lo, hi):
        return lo + (code + 0.5) * (hi - lo) / 16

    angle = 0.27 * pi
    k = [3.4 * cos(angle), 7.0, 3.4 * sin(angle), -2.0]
    pairs = list(zip(k[:2], k[2:], strict=True))
    x, y = pairs[0]
    assert isclose(hypot(x, y), 3.4) and not isclose(hypot(*k[:2]), 3.4)
    assert isclose(atan2(-1, 0) % tau, 1.5 * pi)
    byte = (encode(hypot(x, y), 1, 17) << 4) | encode(atan2(y, x) % tau, 0, pi)
    assert byte == 0x24 and encode(17, 1, 17) == 15
    q = [2, -1]
    directions = [(cos(decode(i, 0, pi)), sin(decode(i, 0, pi))) for i in range(16)]
    table = [dot(q, direction) for direction in directions]
    lookup = decode(byte >> 4, 1, 17) * table[byte & 15]
    explicit = dot(q, [3.5 * cos(9 * pi / 32), 3.5 * sin(9 * pi / 32)])
    assert isclose(lookup, explicit) and isclose(lookup, 1.735216402375939)
    assert isclose(dot(q, pairs[0]), 1.9465430474572698)
    key_bytes = 128 * 64 + 4 * 64 * 2
    assert key_bytes == 8704 and key_bytes + 128 * 128 * 2 == 41472
    print(f"PolarQuant  byte {byte:#04x}, raw lookup score {lookup:.6f}, closed K bytes {key_bytes}")


def check_commvq() -> None:
    """Test a commuting two-row key and a noncommuting value scale."""
    centers = {2: (3, 1), 3: (2, -4)}
    a, b = divmod(131, 64)
    xa, ya = centers[a]
    xb, yb = centers[b]
    key = xa - yb, ya + xb
    assert key == (7, 3)
    q = (2, -1)
    ax, ay = dot(q, (xa, ya)), dot(q, (-ya, xa))
    bx, by = dot(q, (xb, yb)), dot(q, (-yb, xb))
    for angle in (0, -0.3, pi / 3, pi / 2):
        c, s = cos(angle), sin(angle)
        rotated = (key[0] * c - key[1] * s, key[0] * s + key[1] * c)
        gathered = ax * c + ay * s + by * c - bx * s
        assert isclose(dot(q, rotated), gathered)
    assert isclose(gathered, -13)

    embedding = [(1, 2), (3, 4)]
    scale = (2, 3)
    code = (1, 0)
    scaled_code = tuple(i * j for i, j in zip(code, scale, strict=True))
    before = [dot(scaled_code, col) for col in zip(*embedding)]
    after = [dot(code, col) * scale[i] for i, col in enumerate(zip(*embedding))]
    assert before == [2, 4] and after == [2, 6]
    print(f"CommVQ  rotated score {gathered:.0f}, scale before {before} vs after {after}")


if __name__ == "__main__":
    check_skvq()
    check_zipcache()
    check_polarquant()
    check_commvq()
