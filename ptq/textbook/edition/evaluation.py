"""Run python evaluation.py. All token probabilities are invented for the story."""

from math import comb, log2, sqrt
from statistics import mean, stdev


words = "The town clock struck thirteen and every train stopped".split()
block_length = 4


def blocks(width):
    """The OPT evaluator's index pattern. Drop an incomplete block."""
    for start in range(0, len(words) - width + 1, width):
        for target in range(start + 1, start + width):
            yield words[start:target], words[target]


def sliding(history):
    for target in range(1, len(words)):
        yield words[max(0, target - history):target], words[target]


def probabilities(target):
    # Within this little story every word occurs once. We hold its assigned
    # probabilities fixed as the context changes to isolate the scoring mask.
    if target == "thirteen":
        return 1/8, 1/2048
    if target == "stopped":
        return 1/2, 1/2
    return 1/4, 1/2


def evaluate(predictions):
    totals = [0, 0]
    print("Context                 Target      Original    Compressed")
    count = 0
    for context, target in predictions:
        costs = [-log2(p) for p in probabilities(target)]
        print(f"{' '.join(context):23} {target:11} {costs[0]:8.0f} {costs[1]:13.0f}")
        count += 1
        for i in (0, 1):
            totals[i] += costs[i]
    if not count:
        raise ValueError("No scored words. Try a block length from 2 to 9.")
    print(f"Bits on {count} predictions                {totals[0]:8.0f} {totals[1]:13.0f}")
    for label, total in zip(("Original", "Compressed"), totals):
        print(f"{label:12} {total/count:.3f} bits per prediction, "
              f"perplexity {2**(total/count):.3f}")


def standard_error(differences):
    return stdev(differences) / sqrt(len(differences))


def exact_p(lost, gained):
    """Two equal tails of a fair binomial, counting the observed value."""
    n = lost + gained
    tail = sum(comb(n, i) for i in range(min(lost, gained) + 1))
    return min(1, 2 * tail / 2**n)


def main():
    print(f"Disjoint blocks of {block_length}")
    evaluate(blocks(block_length))
    print("\nSliding window of up to three earlier words")
    evaluate(sliding(3))

    stories = [0] * 21 + [1, 1, -1, -1]
    questions = [d for d in stories for _ in range(4)]
    print("\nStandard errors under the two sampling assumptions")
    for label, differences in [("100 independent questions", questions),
                               ("25 independent stories", stories)]:
        print(f"{label:28} {100 * standard_error(differences):.2f} percentage points")

    print("\nHypothetical pairings with the same two score totals")
    for lost, gained in [(0, 16), (21, 37)]:
        print(f"Lost {lost:2}, gained {gained:2}, two-sided p = {exact_p(lost, gained):.7f}")

    gains = [0, -2, 2, 4]
    print(f"\nCalibration draws: mean {mean(gains):.2f} points, "
          f"standard error {standard_error(gains):.2f} points")


if __name__ == "__main__":
    main()
