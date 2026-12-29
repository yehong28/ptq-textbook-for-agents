"""Watch a working weight cross a rounding boundary. Run with python training.py."""

from fractions import Fraction

start = Fraction("1.3")
target = Fraction("2.6")  # Try "3" for the measured label.
rate = Fraction("0.25")   # Try "0.10" with 17 updates.
updates = 8


def code(weight):
    """Nearest integer between 0 and 3. Python rounds half ties to even."""
    return min(3, max(0, round(weight)))


def train(weight, goal, learning_rate, steps):
    """The arriving input is 1, so the predicted output equals the code."""
    prediction = code(weight)
    yield weight, prediction
    for _ in range(steps):
        if 0 <= weight <= 3:
            # The straight-through estimate treats rounding as having slope 1.
            weight += learning_rate * (goal - prediction)
        prediction = code(weight)
        yield weight, prediction


def main():
    print("Code chosen by testing the neighbors", min((1, 2), key=lambda q: (target - q)**2))
    print("Code chosen by testing all levels", min(range(4), key=lambda q: (target - q)**2))
    print("\nUpdates    Weight   Code   Squared error")
    for step, (weight, q) in enumerate(train(start, target, rate, updates)):
        error = (target - q)**2
        print(f"{step:7}    {float(weight):6.2f}   {q:4}   {float(error):.4f}")

    # Both original inputs arrive as 1. Score against the original teacher.
    print("\nMean squared error against the teacher on fresh mixtures")
    print("Cases like the first     Code 2   Code 3")
    for n in (9, 12, 19):
        targets = [2 * start] * n + [start]
        losses = [sum((y - q)**2 for y in targets) / len(targets) for q in (2, 3)]
        print(f"{n:14} of {n+1:2}      {float(losses[0]):.4f}   {float(losses[1]):.4f}")


if __name__ == "__main__":
    main()
