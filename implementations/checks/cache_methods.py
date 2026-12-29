"""Deterministic arithmetic for QJL, GEAR, IntactKV and KVTuner.

Run with Python 3.10+ and assertions enabled. These small, independent inputs
check score scaling, matrix orientation, token indexing and budget arithmetic.
They neither import nor execute repository code. Grid extents and cache states
are predictions from the source, not measurements of a GPU or a model.
"""

from collections import Counter
from math import isclose, pi, sqrt


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def check_qjl() -> None:
    """Apply the outlier mask, recover signed sums and charge both streams."""
    full, outlier = [3, 4, 0, -1], [1, 3, 0, 0]
    inlier = [q - o for q, o in zip(full, outlier, strict=True)]

    def signed_sum(projected, packed):
        signs = [1 if packed & (1 << i) else -1 for i in range(len(projected))]
        return dot(projected, signs)

    def score(multiplier):
        a = signed_sum([multiplier * v for v in inlier], 0b0101)
        b = signed_sum([multiplier * v for v in outlier[:2]], 0b10)
        return sqrt(pi / 2) * (sqrt(5**2 - 4**2) * a / 4 + 4 * b / 2)

    assert isclose(score(1), 5.5 * sqrt(pi / 2))
    assert isclose(score(2), 2 * score(1))
    key_bytes = (256 + 256) // 8 + 2 * 2 + 8 / 32
    value_bytes = 128 * 2 // 8 + 4 * 2 * 2
    pair_bits = 8 * (key_bytes + value_bytes) / (2 * 128)
    assert (key_bytes, value_bytes, pair_bits) == (68.25, 48, 3.6328125)
    # K closes before the read. V evicts after the read.
    read = (256 % 128, min(255, 128) + 1)
    assert read == (0, 129)
    print(f"QJL  score {score(1):.6f}, closed bits {pair_bits}, live K/V at 256 {read}")


def check_gear() -> None:
    """Compare factored and dense corrections on both sides of attention."""
    tokens, features = [3, 1, -1], [1, -2]
    query, probs = [2, 3], [0.5, 0.25, 0.25]
    residual = [[t * f for f in features] for t in tokens]
    key = [dot(query, features) * t for t in tokens]
    value = [dot(probs, tokens) * f for f in features]
    assert key == [dot(query, row) for row in residual] == [-12, -4, 4]
    assert value == [dot(probs, col) for col in zip(*residual)] == [1.5, -3]

    codes = [0, 1, 2, 3] * 4
    word = sum(code << (2 * i) for i, code in enumerate(codes))
    assert word == 0xE4E4E4E4
    lengths = (1000 - 1000 % 64, 128)
    intended = tuple(n // 16 for n in lengths)
    grouped = tuple((n // 64) // 16 for n in lengths)
    assert intended == (60, 8) and grouped == (0, 0)
    assert 2 * (int(1024 * 64 * 0.02) // (2 * 64)) / 64 == 0.3125
    print(f"GEAR  key {key}, value {value}, pack grid widths {grouped} vs {intended}")


def check_intactkv() -> None:
    """Recover the scored targets and align teacher and student rows."""
    window = ["BOS", "a", "b", "c", "d"]
    logits = ["teacher"] + ["after-" + token for token in window[1:]]
    scored = list(zip(logits[:-1], window[1:], strict=True))[1:]
    assert scored == [("after-a", "b"), ("after-b", "c"), ("after-c", "d")]

    prefix = 2
    positions = [3, 5]
    mask = [pos - prefix for pos in positions]
    assert mask == [1, 3]
    teachers = [[90, 91, 5, 8, 2, 7], [92, 93, 1, 4, 6, 3]]
    students = [[5, 9, 2, 4], [1, 6, 6, 3]]
    losses = []
    for teacher, student in zip(teachers, students, strict=True):
        reference = teacher[prefix:]
        assert [reference[i] for i in mask] == [teacher[i] for i in positions]
        losses.append(sum((student[i] - reference[i]) ** 2 for i in mask) / (2 * len(mask)))
    assert losses == [2.5, 1.0] and sum(losses) == 3.5
    assert 2 * 32 * 32 * 128 * 2 * 34 == 17 * 2**20
    print(f"IntactKV  {len(scored)} targets, suffix rows {mask}, layer loss sum {sum(losses)}")


def check_kvtuner() -> None:
    """Expand the published per-token Llama 4_0 choices and check coverage."""
    groups = [
        ([0], (4, 8)),
        ([1, 2, 3, 4, 7, 13, 18, 25, 27, 31], (4, 2)),
        ([5, 6, 12, 21, 26, 28], (4, 4)),
        ([8, 9, 10, 11, 14, 15, 16, 17, 20, 30], (4, 4)),
        ([19, 22], (4, 2)),
        ([23, 24, 29], (4, 2)),
    ]
    assert sorted(i for rows, _ in groups for i in rows) == list(range(32))
    assignment = {i: pair for rows, pair in groups for i in rows}
    assert Counter(assignment.values()) == {(4, 8): 1, (4, 2): 15, (4, 4): 16}
    bits = sum(len(rows) * sum(pair) for rows, pair in groups) / 64
    assert bits == sum(map(sum, assignment.values())) / 64 == 3.59375
    # A duplicate index changes the grouped cost even at uniform KV4.
    rows = list(range(48)) + [25]
    assert (len(rows) * 4, len(set(rows)) * 4) == (196, 192)
    # Flattening two or more channels with T=33 crosses the channel boundary.
    channels = [c for c in range(32) for _ in range(33)]
    assert Counter(channels[32:64]) == {0: 1, 1: 31}
    x = [-1, 0, 1, 2]
    scale = (max(x) - min(x)) / 3
    offset = round(min(x) / scale) - (-2)
    codes = [min(1, max(-2, round(v / scale - offset))) for v in x]
    assert codes == [-2, -1, 0, 1] and [(c + offset) * scale for c in codes] == x
    print(f"KVTuner  {len(assignment)} layers, {bits} nominal bits, int8 codes {codes}")


if __name__ == "__main__":
    check_qjl()
    check_gear()
    check_intactkv()
    check_kvtuner()
