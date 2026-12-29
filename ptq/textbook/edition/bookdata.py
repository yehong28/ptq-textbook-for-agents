"""Reading order and reproducible text splits for the final project."""

from pathlib import Path
import re

HERE = Path(__file__).resolve().parent
CHAPTERS = ["one-byte", "levels", "sample", "repair", "target", "training", "outlier",
            "rotation", "dictionary", "allocation", "file", "cache", "speed", "calibration",
            "evaluation", "answer"]


def paragraphs(slug):
    src = (HERE / (slug+".md")).read_text(encoding="utf-8")
    for block in re.split(r"\n\s*\n", src.split("\n## Problems")[0]):
        if block.startswith(("#", "!", "|", ">", "<")) or "](" in block:
            continue
        cleaned = re.sub("[^a-z]+", " ", block.lower()).strip()
        if cleaned:
            yield cleaned


def export_corpus():
    dest = HERE / "corpus"
    dest.mkdir(exist_ok=True)
    for part, chapters in [("train", CHAPTERS[:10]), ("calibration", CHAPTERS[10:13]),
                           ("test", CHAPTERS[13:])]:
        lines = [p for chapter in chapters for p in paragraphs(chapter)]
        (dest / (part+".txt")).write_text("\n".join(lines)+"\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    export_corpus()
