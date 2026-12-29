"""Check reviewer attribution and exact spans against the local ICLR 2027 archive."""
from pathlib import Path
import argparse
import json
import re

HERE = Path(__file__).resolve().parent
BOOK = HERE.parents[1] / "textbook"
EXCERPT = re.compile(
    r'^> “(.+)”\n>\n> \[Reviewer (\w+) · (Official review|Follow-up)\]'
    r'\((https://openreview\.net/forum\?id=(\w+)&noteId=(\w+))\)', re.M)


def excerpts(path):
    text = path.read_text(encoding="utf8")
    matches = EXCERPT.findall(text)
    assert len(matches) == text.count("> “") == text.count("> [Reviewer "), path
    return matches


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notes", type=Path, nargs="?",
                        default=HERE.parents[2] / "tmp/ptq_reviews/2027/notes.jsonl")
    args = parser.parse_args()
    guides = excerpts(HERE/"negative_directions.md") + excerpts(HERE/"quantization_setbacks.md")
    cases = excerpts(BOOK/"negative-results.md")
    chapters = [item for name in ("post-training", "qat-finetuning")
                for path in sorted((BOOK/name).glob("[0-9][0-9]-*.md"))
                for item in excerpts(path)]
    assert cases == chapters and set(cases) <= set(guides)
    assert set(excerpts(BOOK/"post-training/chapters/04-reconstruction.md")) <= set(cases)
    assert len(guides) == len({x[-2] for x in guides}) == 25 and len(cases) == 15
    requested = {x[-1]: x for x in guides}
    with args.notes.open(encoding="utf8") as archive:
        for line in archive:
            row = json.loads(line)
            if row["note_id"] not in requested:
                continue
            quote, who, role, url, forum, nid = requested.pop(row["note_id"])
            kind = "official_review" if role == "Official review" else "official_comment"
            assert row["signature"] == "Reviewer_" + who and row["original_kind"] == kind, nid
            assert row["note_url"] == url and row["forum_id"] == forum, nid
            assert row["license"] == "CC BY 4.0", nid
            assert quote.count("**") == 2, nid
            # Keep spelling, punctuation, whitespace and case exactly as stored.
            assert any(isinstance(v, str) and quote.replace("**", "") in v
                       for v in row["content"].values()), nid
    assert not requested, requested.keys()
    print(f"Verified {len(guides)} reviewer excerpts, including all {len(cases)} textbook cases.")


if __name__ == "__main__":
    main()
