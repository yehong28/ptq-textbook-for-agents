"""Run python dictionary.py. All examples use exact integers or fractions."""

from fractions import Fraction as F
from statistics import mean


def distance(pair, entry, second=1):
    a, b = pair
    x, y = entry
    return (a - x)**2 + second * (b - y)**2


def nearest(pair, book):
    return min(book, key=lambda entry: distance(pair, entry))


def fit_once(pairs, book):
    groups = {entry: [] for entry in book}
    for pair in pairs:
        groups[nearest(pair, book)].append(pair)
    # Leave an empty entry where it was.
    return [tuple(map(mean, zip(*group))) if group else entry
            for entry, group in groups.items()]


def compare_pairs():
    seeds = [(F(i, 2), y) for i, y in [(-7, -3), (-1, -1), (1, 1), (7, 3)]]
    pairs = seeds + [(F(i, 2), y) for i, y in [(-5, -3), (-3, -1), (3, 1), (5, 3)]]
    corners = [(x, y) for x in (-2, 2) for y in (-2, 2)]
    fitted = fit_once(pairs, seeds)
    print("Fitted dictionary", [tuple(map(float, entry)) for entry in fitted])
    assert fit_once(pairs, fitted) == fitted
    for label, book in [("First guess", seeds), ("Fitted", fitted), ("Corners", corners)]:
        cost = mean(distance(p, nearest(p, book)) for p in pairs)
        print(f"{label:12} average squared distance {float(cost):.2f}")
    target = (1, F("2.5"))
    for entry in ((1, 1), (3, 3)):
        print(f"{entry}  weight distance squared {float(distance(target, entry)):.2f}"
              f"  mean squared output error {float(distance(target, entry, 4)):.2f}")


def replay(left, right):
    # Three (1, 1) inputs and one (1, -1) give a repair coefficient of 1/2.
    def fit(second):
        return (3 * abs(left) + 4 * abs(second)) / 7

    def round_to(x, s):
        return s if x >= 0 else -s

    print(f"\nRow ({float(left)}, {float(right)})")
    print("                         s   second seen   second stored     loss")
    saved = right
    for label in ("First pass", "Refit on saved values", "New pass"):
        s = fit(saved)
        q = round_to(left, s)
        if label != "Refit on saved values":
            saved = right + (left - q) / 2
        t = round_to(saved, s)
        loss = F(3, 4) * (left - q)**2 + (saved - t)**2
        print(f"{label:21} {float(s):4.2f} {float(saved):13.2f} "
              f"{float(t):15.2f} {float(loss):8.4f}")
        if label != "Refit on saved values":
            errors = [(left + sign * right) - (q + sign * t) for sign in (1, 1, 1, -1)]
            assert mean(e**2 for e in errors) == loss


def file_size(index_bits, rows_per_book):
    rows, pairs_per_row = 1024, 4096 // 2
    code_bytes = rows * ((pairs_per_row * index_bits + 7) // 8)
    books = (rows + rows_per_book - 1) // rows_per_book
    return code_bytes + books * (2**index_bits) * 2 * 2


if __name__ == "__main__":
    compare_pairs()
    replay(F("0.90"), F("-0.41"))
    replay(F("1.11"), F("-0.20"))
    for rows in (1, 8, 1024):
        print(f"{rows:4} rows per dictionary, {file_size(8, rows):,} bytes")
    print(f"With nine bits, add {file_size(9, 8) - file_size(8, 8):,} bytes")
