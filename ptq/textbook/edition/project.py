"""A small language model trained and quantized on the book itself.

Run python project.py. Optional: use python project.py --export DIR to write
the fitted model to a fresh file in an existing directory.
"""

from argparse import ArgumentParser
from collections import Counter
from math import exp, log, log2
from pathlib import Path
from struct import pack, unpack
from string import ascii_lowercase

HERE = Path(__file__).resolve().parent
ALPHABET = " " + ascii_lowercase
N = len(ALPHABET)
SLOTS = (N + 3) // 4  # 4 two-bit fields in each byte
RECORD = SLOTS + 2    # a binary16 step after each row


def transitions(part):
    """One paragraph per line. Never predict across paragraph breaks."""
    data = (HERE / "corpus" / f"{part}.txt").read_text(encoding="utf-8")
    pairs = Counter()
    for line in data.splitlines():
        ids = [ALPHABET.index(c) for c in line]
        pairs.update(zip(ids, ids[1:]))
    return pairs


def half(value):
    return unpack("<e", pack("<e", value))[0]


def train(pairs):
    # Input i selects a column. Output j is a possible next character.
    return [[half(log(1 + pairs[i, j])) for i in range(N)] for j in range(N)]


def encode(row, factor):
    step = half(factor * max(row) / 3) or 1.0
    codes = [min(3, round(w / step)) for w in row]
    payload = bytearray(SLOTS)
    for i, code in enumerate(codes):
        payload[i // 4] |= code << (2 * (i % 4))
    return bytes(payload) + pack("<e", step)


def decode(data):
    if len(data) != N * RECORD:
        raise ValueError("Wrong file length")
    weights = []
    for start in range(0, len(data), RECORD):
        blob = data[start:start + RECORD]
        if blob[SLOTS - 1] >> 6:
            raise ValueError("Nonzero padding")
        step = unpack("<e", blob[SLOTS:])[0]
        weights.append([step * ((blob[i // 4] >> (2 * (i % 4))) & 3)
                        for i in range(N)])
    return weights


def fit(weights, calibration, factors):
    """Choose one step per row by the output error on calibration inputs."""
    counts = [sum(calibration[i, j] for j in range(N)) for i in range(N)]
    records = []
    for row in weights:
        choices = []
        for factor in factors:
            record = encode(row, factor)
            step = unpack("<e", record[-2:])[0]
            errors = []
            for i, w in enumerate(row):
                code = (record[i // 4] >> (2 * (i % 4))) & 3
                errors.append(counts[i] * (w - step * code)**2)
            choices.append((sum(errors), record))
        records.append(min(choices, key=lambda pair: pair[0])[1])
    return b"".join(records)


def probabilities(weights, current):
    logits = [row[current] for row in weights]
    peak = max(logits)
    mass = [exp(value - peak) for value in logits]
    total = sum(mass)
    return [v / total for v in mass]


def score(weights, pairs):
    bits = 0.0
    correct = 0
    for i in range(N):
        p = probabilities(weights, i)
        top = p.index(max(p))   # ties go to the earlier character
        correct += pairs[i, top]
        bits -= sum(pairs[i, j] * log2(p[j]) for j in range(N))
    n = sum(pairs.values())
    return 2**(bits/n), correct


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--export", type=Path)
    args = cli.parse_args()
    train_pairs, cal, test = map(transitions, ("train", "calibration", "test"))
    print("Transitions", *(sum(p.values()) for p in (train_pairs, cal, test)))
    model = train(train_pairs)
    fixed = fit(model, cal, [1])
    fitted = fit(model, cal, [i / 100 for i in range(100, 49, -1)])
    print("Row records changed", sum(fixed[k:k+RECORD] != fitted[k:k+RECORD]
                                     for k in range(0, len(fitted), RECORD)))
    h = ALPHABET.index("h")
    print("Fixed record for h", fixed[h*RECORD:(h+1)*RECORD].hex(" "))
    print("Method          Bytes    Cal PPL   Test PPL   Test hits   P(h|t)")
    for title, weights, size in [("Original", model, N*N*2),
                                 ("Fixed", decode(fixed), len(fixed)),
                                 ("Fitted", decode(fitted), len(fitted))]:
        cppl, _ = score(weights, cal)
        tppl, hits = score(weights, test)
        p = probabilities(weights, ALPHABET.index("t"))[ALPHABET.index("h")]
        print(f"{title:12} {size:8} {cppl:10.4f} {tppl:10.4f} {hits:11,} {p:8.4f}")
        if weights is not model:
            mse = sum(n * sum((a[i]-b[i])**2 for a,b in zip(model,weights))
                      for (i,j), n in cal.items()) / sum(cal.values())
            print(f"  Calibration mean squared vector error {mse:.4f}")
    print("Single guesses on three contexts, with test hits")
    for letter in "th ":
        i = ALPHABET.index(letter)
        print(f"  After {letter!r}", end=" ")
        for weights in (model, decode(fixed), decode(fitted)):
            p = probabilities(weights, i)
            j = p.index(max(p))
            print(f" {ALPHABET[j]!r} ({test[i, j]})", end="")
        print()
    if args.export:
        # The export rule was fixed before looking at the held-out scores.
        path = args.export / "letters.bin"
        with path.open("xb") as fp:
            fp.write(fitted)
        assert decode(path.read_bytes()) == decode(fitted)
        print(f"Read back all {path.stat().st_size} bytes from {path}")


if __name__ == "__main__":
    main()
