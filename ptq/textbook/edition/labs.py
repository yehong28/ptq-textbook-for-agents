"""Build the offline workbook labs and run them from an isolated extraction."""

import io
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

from bookdata import CHAPTERS


HERE = Path(__file__).resolve().parent
OUT = HERE.parents[2] / "output" / "quantization-labs.zip"
PROGRAMS = [f"{name.replace('-', '_')}.py" for name in CHAPTERS] + ["project.py"]
ARCHIVE = HERE.parents[1] / "research_opportunities" / "pilot" / "cached_demo.csv"


def instructions():
    chapter_list = []
    for i, (name, program) in enumerate(zip(CHAPTERS, PROGRAMS), 1):
        with (HERE / f"{name}.md").open(encoding="utf-8") as chapter:
            title = chapter.readline().strip().removeprefix("# ")
        chapter_list.append(f"{i:2}. {program:17}  {title}")
    return """Quantization workbook
From one byte to the cost of a correct answer

Open one-byte.html in a browser to try the first experiment offline.

Use Python 3.10 or newer. All the programs run with the standard library.
Open a terminal in the extracted folder. Try these commands in order.

    python one_byte.py
    python check_examples.py
    python project.py

If the Python 3 command on your system is python3 or py, use that instead.
The checks cover the original chapter examples. Run them before editing.

""" + "\n".join(chapter_list) + """

For all three synthetic conditions in Chapter 14, run

    python calibration.py cached_demo.csv

Keep the three text files in corpus beside project.py. The project trains
a character predictor, compresses it, then measures held-out performance.
To save the fitted model as a new file named letters.bin, run

    python project.py --export .

This writes 243 bytes and checks the decoded weights. It will refuse to
overwrite an existing letters.bin.
"""


def package():
    files = PROGRAMS + ["check_examples.py", "one-byte.html"]
    files += [f"corpus/{part}.txt" for part in ("train", "calibration", "test")]
    payload = {name: (HERE / name).read_bytes() for name in files}
    payload["cached_demo.csv"] = ARCHIVE.read_bytes()
    payload["README.txt"] = instructions().encode("utf-8")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as bundle:
        for name, data in payload.items():
            member = zipfile.ZipInfo("quantization-labs/" + name)
            bundle.writestr(member, data, compress_type=zipfile.ZIP_DEFLATED,
                            compresslevel=9)
    return archive.getvalue()


def verify(data):
    with TemporaryDirectory() as scratch:
        with zipfile.ZipFile(io.BytesIO(data)) as bundle:
            assert bundle.testzip() is None
            bundle.extractall(scratch)
        folder = Path(scratch) / "quantization-labs"

        def run(*args):
            result = subprocess.run(
                [sys.executable, "-B", "-X", "utf8", *args],
                cwd=folder, capture_output=True, encoding="utf-8", timeout=60,
            )
            if result.returncode:
                raise RuntimeError(f"{args} failed\n{result.stdout}\n{result.stderr}")
            return result.stdout + result.stderr

        for name in PROGRAMS:
            assert run(name).strip(), name
        assert "Ran 16 tests" in run("check_examples.py")
        assert run("calibration.py", "cached_demo.csv").count("from CSV") == 3
        run("project.py", "--export", ".")
        assert (folder / "letters.bin").stat().st_size == 243
        assert "Quantization workbook" in (folder / "one-byte.html").read_text("utf-8")


if __name__ == "__main__":
    content = package()
    verify(content)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(content)
    print(f"Verified {len(PROGRAMS)} programs, 16 checks and a 243-byte export in {OUT}")
