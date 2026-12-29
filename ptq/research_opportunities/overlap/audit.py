"""Read-only comparison of two JSONL pools. Outputs evidence for human review."""
import argparse
from collections import Counter, defaultdict
from fractions import Fraction
import json
from pathlib import Path
import re
import unicodedata


def tokens(value):
    if not isinstance(value, str):
        raise ValueError("expected a string")
    text = unicodedata.normalize("NFKC", value).casefold().replace("−", "-")
    out = tuple(re.findall(r"[^\W_]+|[-+*/=<>%×÷]", text))
    if not out:
        raise ValueError("field has no usable tokens")
    return out


def records(path, calibration):
    seen = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line, raw in enumerate(stream, 1):
            if not raw.strip():
                continue
            try:
                item = json.loads(raw)
                if not isinstance(item, dict):
                    raise ValueError("expected a JSON object")
                fields = {"id", "stem", "options", "completion"}
                if calibration:
                    fields.add("text")
                if set(item) - fields:
                    raise ValueError("unknown fields " + ", ".join(sorted(set(item) - fields)))
                key = item.get("id")
                if not isinstance(key, str) or not key.strip() or key in seen:
                    raise ValueError("id must be a nonempty unique string")
                seen.add(key)
                stem = tokens(item["stem"]) if "stem" in item else ()
                options = item.get("options", [])
                if not isinstance(options, list) or (options and not stem):
                    raise ValueError("options must be a list and require a stem")
                options = tuple(sorted(tokens(opt) for opt in options))
                answer = tokens(item["completion"]) if "completion" in item else ()
                other = tokens(item["text"]) if "text" in item else ()
                if not (stem or answer or other):
                    raise ValueError("missing stem, completion or calibration text")
            except ValueError as exc:
                raise ValueError(f"{path} line {line}: {exc}") from exc
            yield key, stem, options, answer, other
    if not seen:
        raise ValueError(f"{path} contains no records")


def audit(calibration, heldout, threshold=Fraction(4, 5), min_completion=4, max_checks=2_000_000):
    try:
        threshold = Fraction(str(threshold))
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError("threshold must be a decimal or fraction in (0, 1]") from exc
    if calibration.resolve() == heldout.resolve():
        raise ValueError("use distinct input paths")
    if not 0 < threshold <= 1 or min_completion < 1 or max_checks < 1:
        raise ValueError("threshold must be in (0, 1] and limits must be positive")
    exact = defaultdict(list)
    by_word = defaultdict(list)
    completions = {}
    test_n = test_stems = test_options_n = test_long = 0
    for test_id, stem, options, answer, _ in records(heldout, False):
        test_n += 1
        test_options_n += bool(options)
        if stem:
            test_stems += 1
            exact[stem].append((test_id, options))
            words = frozenset(stem)
            if len(words) >= 5:
                test_long += 1
                for word in words:
                    by_word[word].append((test_id, words))
        if answer:
            completions[test_id] = answer
    freq = Counter(word for answer in completions.values() for word in set(answer))
    anchors = defaultdict(list)
    for test_id, answer in completions.items():
        if len(answer) >= min_completion:
            pos = min(range(len(answer)), key=lambda i: freq[answer[i]])
            anchors[answer[pos]].append((test_id, pos, answer))

    checks = 0
    matches = []
    counts = Counter()
    n_cal = cal_stems = cal_options = cal_long = 0

    def charge():
        nonlocal checks
        checks += 1
        if checks > max_checks:
            raise ValueError("candidate check limit exceeded, split the calibration pool or raise --max-checks")

    for cal_id, stem, options, answer, other in records(calibration, True):
        n_cal += 1
        cal_stems += bool(stem)
        cal_options += bool(options)
        flags = defaultdict(set)
        scores = {}
        for test_id, test_options in exact.get(stem, ()):
            charge()
            flags[test_id].add("stem_exact")
            if options and options == test_options:
                flags[test_id].add("stem_options_exact")
        words = set(stem)
        if len(words) >= 5:
            cal_long += 1
            # For Jaccard >= t, at least ceil(t * len(words)) must be shared.
            # Every qualifying pair therefore shares a word in this prefix.
            required = -(-threshold.numerator * len(words) // threshold.denominator)
            ordered = sorted(words, key=lambda word: (len(by_word.get(word, ())), word))
            visited = set(flags)
            for word in ordered[:len(words) - required + 1]:
                for test_id, test_words in by_word.get(word, ()):
                    charge()
                    if test_id in visited:
                        continue
                    visited.add(test_id)
                    score = Fraction(len(words & test_words), len(words | test_words))
                    if score >= threshold:
                        flags[test_id].add("near_stem_candidate")
                        scores[test_id] = round(float(score), 6)
        for field in (stem, *options, answer, other):
            for i, token in enumerate(field):
                for test_id, pos, ending in anchors.get(token, ()):
                    charge()
                    start = i - pos
                    if start >= 0 and field[start:start + len(ending)] == ending:
                        flags[test_id].add("heldout_completion_span")
        for test_id, signals in sorted(flags.items()):
            if len(matches) >= 50_000:
                raise ValueError("more than 50000 flagged pairs, split the calibration pool")
            counts.update(signals)
            matches.append(dict(calibration_id=cal_id, heldout_id=test_id,
                                flags=sorted(signals), near_jaccard=scores.get(test_id)))
    return dict(
        settings=dict(near_threshold=str(threshold), min_distinct_stem_tokens=5,
                      min_completion_tokens=min_completion, max_checks=max_checks),
        summary=dict(calibration_rows=n_cal, heldout_rows=test_n,
                     calibration_stems=cal_stems, heldout_stems=test_stems,
                     calibration_with_options=cal_options, heldout_with_options=test_options_n,
                     calibration_near_eligible=cal_long, heldout_near_eligible=test_long,
                     supplied_completions=len(completions),
                     skipped_short_completions=sum(len(v) < min_completion for v in completions.values()),
                     candidate_checks=checks, flagged_pairs=len(matches),
                     flagged_calibration_rows=len({row["calibration_id"] for row in matches}),
                     flagged_heldout_rows=len({row["heldout_id"] for row in matches}),
                     pairs_per_flag=dict(sorted(counts.items()))),
        matches=matches,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("heldout", type=Path)
    parser.add_argument("--threshold", default="0.8", help="minimum near-stem Jaccard, default 0.8")
    parser.add_argument("--min-completion-tokens", type=int, default=4,
                        help="shortest held-out completion to search for, default 4")
    parser.add_argument("--max-checks", type=int, default=2_000_000,
                        help="abort if index visits exceed this count, default 2000000")
    parser.add_argument("--output", type=Path, help="new JSON file, defaults to stdout")
    args = parser.parse_args()
    try:
        result = audit(args.calibration, args.heldout, args.threshold,
                       args.min_completion_tokens, args.max_checks)
        if args.output:
            with args.output.open("x", encoding="utf-8") as dest:
                json.dump(result, dest, indent=2)
                dest.write("\n")
        else:
            print(json.dumps(result, indent=2))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
