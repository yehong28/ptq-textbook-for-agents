"""Reasoning time under hypothetical rates. Run with python answer.py.

Counts and means from Lian et al., arXiv:2606.25519v2, Tables 1 and 2,
Qwen3-30B, BF16 and GPTQ INT3. The prompt counts are in section 3.
"""

from fractions import Fraction

# Task, requests, correct in original and compressed, respective mean lengths
tasks = [
    ("AIME25", 30, 26, 25, 18587, 18857),
    ("GSM8K", 100, 97, 94, 865, 964),
    ("GPQA-D", 100, 71, 74, 6071, 7233),
    ("BBH", 100, 84, 90, 1692, 1932),
    ("LCB", 100, 21, 23, 15374, 17583),
    ("MBPP", 100, 89, 84, 3330, 5114),
]
copies_of_mbpp = 1
multiplier = Fraction("1.60")


def totals(queue):
    # One pass through the queue. Include all attempts in the work.
    before = after = solved_before = solved_after = 0
    for name, n, b, q, length_b, length_q in queue:
        before += n * length_b
        after += n * length_q
        solved_before += b
        solved_after += q
    return before, after, solved_before, solved_after


def threshold(queue):
    before, after, b, q = totals(queue)
    return Fraction(after * b, before * q)


def main():
    programming = tasks[-1:]
    rest = tasks[:-1]
    mixed = rest + programming * copies_of_mbpp
    for label, queue in [("Programming", programming), ("Mixed", mixed)]:
        before, after, b, q = totals(queue)
        print(f"{label} queue")
        print(f"  Original     {before:,} tokens, {b} correct, {before/(100*b):.2f} s/success")
        print(f"  Compressed   {after:,} tokens, {q} correct, {after/(100*float(multiplier)*q):.2f} s/success")
        print(f"  Speed needed to tie on time per attempt {after/before:.3f}x")
        print(f"  Speed needed to tie on time per success {float(threshold(queue)):.3f}x")

    for copies in range(1, 1001):
        if threshold(rest + programming * copies) > multiplier:
            print(f"Original first wins on cost per success at {copies} copies of MBPP.")
            break
    else:
        print("No win for the original in the first 1,000 mixtures.")


if __name__ == "__main__":
    main()
