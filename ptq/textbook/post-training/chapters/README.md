# Post-Training Quantization

[Read the illustrated chapters](../../../../output/ptq-chapters.html) · [Print edition](../../../../output/pdf/ptq-chapters.pdf)

| Chapter | Worked example | Python |
| --- | --- | --- |
| 1. [Weight-only quantization](01-weights.md) | Rounding a weight away from its nearest value reduces the output error by 83%. | [weights.py](examples/weights.py) |
| 4. [Block reconstruction and error propagation](04-reconstruction.md) | Three reconstruction objectives choose three different rows on the same three tokens. | [reconstruction.py](examples/reconstruction.py) |
| 8. [Mixed precision and sparse exceptions](08-mixed-precision.md) | Restoring a weight to its original value more than triples the error. A fitted exception performs better. | [mixed_precision.py](examples/mixed_precision.py) |
| 12. [Mixture-of-experts quantization](12-experts.md) | Two expert errors cancel. Replaying the token with changed router scores reveals how much the cancellation depends on the route. | [experts.py](examples/experts.py) |

The HTML file includes its fonts, equations, diagrams and example downloads. Open it locally in a browser. Links to the papers require a connection.

## Negative results

Each chapter ends with a worked comparison and an experiment to distinguish competing explanations. Follow the links to [grid selection after adaptive rounding](01-weights.md#negative-results), [error correction at two bits](04-reconstruction.md#negative-results), [the cost of a larger dictionary](08-mixed-precision.md#negative-results) and [expert allocation under a fixed budget](12-experts.md#negative-results). Numerical examples in the Python files illustrate the chapter mathematics. The empirical tables come from the linked papers.

## Running the examples

From this directory, run the following commands with Python 3.11 or later and NumPy installed.

```sh
python examples/weights.py
python examples/reconstruction.py
python examples/mixed_precision.py
python examples/experts.py
```

These scripts check the derivations and examples on small arrays. Benchmark results in the chapters come from the cited papers.

## Editing and rebuilding

Edit the Markdown files in this directory. The small renderer supports the headings, tables, figures, links, math and Python blocks used here. The seven SVG figures are already included. Run `python figures.py` to regenerate them after changing a drawing.

To rebuild the reader, install Node.js 22 and run these commands from this directory.

```sh
npm install --no-save katex@0.16.25 playwright@1.62.1 pdf-lib@1.17.1
node build.cjs
```

Printing uses an installed copy of Google Chrome. The first pass reads the destinations of the chapter headings. The second adds page numbers to the contents and verifies that the destinations stayed fixed. Use `node build.cjs --html-only` to build just the offline reader with Node.js and KaTeX. The output paths assume the directory structure of this distribution.
