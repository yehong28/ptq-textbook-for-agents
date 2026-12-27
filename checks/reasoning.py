"""Separate truncation, audited intermediate success, parsing and score shifts."""

from dataclasses import dataclass

import numpy as np
from numpy.testing import assert_allclose


@dataclass(frozen=True)
class Outcome:
    # Events come from synthetic, already audited answer candidates.
    end: int
    first_valid: int | None
    final_correct: bool | None   # None means the final format was invalid.
    contains_marker: bool


def classify(run, cap):
    if run.end > cap:
        return "capped"
    if run.final_correct is None:
        return "unparsed"
    if run.final_correct:
        return "pass"
    if run.first_valid is not None and run.first_valid < run.end:
        return "reversed"
    return "wrong"


def budgets():
    # Extending the cap leaves the same generated prefix in this fixture.
    runs = [
        Outcome(12, 7, True, True),
        Outcome(8, 3, False, False),
        Outcome(6, None, False, True),
        Outcome(7, 4, None, False),
        Outcome(5, 5, True, True),
        Outcome(13, None, False, False),
    ]
    short, long = [np.array([classify(r, b) for r in runs]) for b in (8, 16)]
    assert short.tolist() == ["capped", "reversed", "wrong",
                              "unparsed", "pass", "capped"]
    assert long.tolist() == ["pass", "reversed", "wrong",
                             "unparsed", "pass", "wrong"]
    correct = short == "pass"
    assert_allclose([correct.mean(), (long == "pass").mean()], [1/6, 2/6])
    # Incorrect denominators and marker heuristics are negative controls.
    conditional = correct[short != "capped"].mean()
    assert_allclose(conditional, 1/4)
    markers = np.array([r.contains_marker for r in runs])
    assert markers.sum() == 3 and (short == "reversed").sum() == 1
    assert not np.any(markers & (short == "reversed"))
    ref = np.array([1, 1, 1, 1, 0, 0], dtype=bool)
    assert (ref & ~correct).sum() == 4 and (~ref & correct).sum() == 1
    print("Pass at caps 8 and 16 = 1/6 and 2/6, completed-only at 8 = 1/4")
    print("Lost / gained at 8 = 4 / 1, marker hits / verified reversals = 3 / 1")


def common_prefix():
    # Reference and candidate logits for the same two actions in one context.
    a, b = np.array([.01, 0.]), np.array([0., .01])
    p = np.exp(a - np.logaddexp.reduce(a))
    log_q = b - np.logaddexp.reduce(b)
    kl = p @ (np.log(p) - log_q)
    assert 0 < kl < .0001 and a.argmax() != b.argmax()
    # Common logit shifts change raw scores without changing probabilities.
    shifted = a + 50
    assert_allclose(shifted - np.logaddexp.reduce(shifted), np.log(p))
    print(f"Reference action flips at a common prefix with KL = {kl:.6f} nats")


if __name__ == "__main__":
    budgets()
    common_prefix()
