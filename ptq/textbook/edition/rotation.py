"""Turn two weight rows and their shared input. Run with python rotation.py.

Use exact fractions until the final printed columns. Try removing one row
from the experiment. Does your preferred turn change?
"""

from fractions import Fraction

inputs = (9, 1)
rows = [(1, 3), (5, 9)]


def turn(vector, direction):
    """Use 1 for the chapter's rotation, -1 for its inverse, 0 for no turn."""
    a, b = vector
    if direction == 0:
        return a, b
    return Fraction(4 * a - direction * 3 * b, 5), Fraction(direction * 3 * a + 4 * b, 5)


def quantize(vector):
    step = Fraction(max(map(abs, vector)), 3)
    if step == 0:
        return tuple(vector)
    return tuple(step * round(value / step) for value in vector)


def dot(row, vector):
    return sum(w * x for w, x in zip(row, vector))


def trial(direction):
    turned = turn(inputs, direction)
    assert turn(turned, -direction) == inputs
    assert dot(turned, turned) == dot(inputs, inputs)

    rounded_input = quantize(turned)
    outputs = []
    cost = 0
    for row in rows:
        turned_row = turn(row, direction)
        target = dot(row, inputs)
        assert dot(turned_row, turned) == target
        output = dot(quantize(turned_row), rounded_input)
        outputs.append(output)
        cost += (target - output) ** 2
    return max(map(abs, turned)), outputs, cost


def main():
    print("Targets", [dot(row, inputs) for row in rows])
    print("Choice       Peak     Squared error      Outputs")
    for name, direction in (("Original", 0), ("Forward", 1), ("Reverse", -1)):
        peak, outputs, cost = trial(direction)
        values = "  ".join(f"{float(output):8.4f}" for output in outputs)
        print(f"{name:10}{float(peak):7.2f}{float(cost):18.4f}    {values}")


if __name__ == "__main__":
    main()
