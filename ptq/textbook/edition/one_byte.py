"""One byte, four weights. Run with python one_byte.py.

Try changing the sign of the last entry in v. Do B and C still agree?
"""

from fractions import Fraction

# Fractions keep the tie exact. We round only for display.
w = (-1, Fraction("-0.40"), Fraction("0.25"), 2)
u = (1, 1, 1, 1)
v = (1, 1, -1, 1)
x = (0, 1, 0, 0)
A, B, C = 0x17, 0x07, 0x16


def decode(byte):
    """Read two bits at a time, starting on the left. Code 1 means zero."""
    codes = [(byte >> shift) & 0b11 for shift in (6, 4, 2, 0)]
    return tuple(code - 1 for code in codes)


def predict(row, inputs):
    return sum(weight * value for weight, value in zip(row, inputs))


def mean_loss(row, batch):
    errors = [predict(w, item) - predict(row, item) for item in batch]
    return sum(error**2 for error in errors) / len(batch)


def main():
    print("Mean squared output error")
    print("v in 10       A       B    Best of all 256 bytes")
    for count in (6, 7, 8):
        batch = [u] * (10 - count) + [v] * count
        losses = [mean_loss(decode(byte), batch) for byte in range(256)]
        best = min(losses)
        winners = [byte for byte, loss in enumerate(losses) if loss == best]
        names = [name for name, byte in zip("ABC", (A, B, C)) if byte in winners]
        summary = f"{len(winners)} tied" if len(winners) > 1 else "1 winner"
        if names:
            summary += f", including {', '.join(names)}"
        print(f"{count:7}  {float(losses[A]):.4f}  {float(losses[B]):.4f}    {summary}")

    print("\nPredictions          u      v      x")
    for name, row in [("Original", w), ("B", decode(B)), ("C", decode(C))]:
        values = [predict(row, item) for item in (u, v, x)]
        print(f"{name:15}" + "".join(f"{float(value):7.2f}" for value in values))


if __name__ == "__main__":
    main()
