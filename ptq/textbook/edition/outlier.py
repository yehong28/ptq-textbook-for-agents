"""Move scale between one input channel and two rows of weights.

Run with python outlier.py. Try changing the input to (6, 1).
All steps and outputs in this experiment are exact fractions.
"""

from fractions import Fraction

inputs = (9, 1)
rows = [(1, 3), (5, 9)]


def quantize(vector):
    step = Fraction(max(map(abs, vector)), 3)
    if step == 0:
        return tuple(vector)
    # Python resolves a halfway case by choosing the even integer.
    return tuple(step * round(value / step) for value in vector)


def dot(row, vector):
    return sum(w * x for w, x in zip(row, vector))


def trial(divisor):
    scaled_input = (Fraction(inputs[0], divisor), inputs[1])
    rounded_input = quantize(scaled_input)
    rounded_rows = []
    outputs = []
    total = 0
    for row in rows:
        scaled_row = (row[0] * divisor, row[1])
        reference = dot(row, inputs)
        assert dot(scaled_row, scaled_input) == reference
        rounded = quantize(scaled_row)
        output = dot(rounded, rounded_input)
        rounded_rows.append(rounded)
        outputs.append(output)
        total += (reference - output) ** 2
    return rounded_input, rounded_rows, outputs, total


def show(values):
    return "(" + ", ".join(map(str, values)) + ")"


def main():
    results = {d: trial(d) for d in range(1, 10)}
    print("Target outputs", show(dot(row, inputs) for row in rows))
    print("Divisor    Outputs               Sum of squared errors")
    for d, (_, _, outputs, total) in results.items():
        print(f"{d:7}    {show(outputs):22}{total}")
    best = min(result[-1] for result in results.values())
    print("\nBest choices after rounding")
    for d, (vector, weights, _, total) in results.items():
        if total == best:
            print(f"Divide by {d}   Input {show(vector)}   Rows", *map(show, weights))


if __name__ == "__main__":
    main()
