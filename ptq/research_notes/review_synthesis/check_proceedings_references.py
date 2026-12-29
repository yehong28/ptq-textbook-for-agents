"""Spot citation errors in the paper library after a build using local page text.

An occurrence check cannot verify the model, configuration, column or direction
of a comparison. It also skips integers, the sign and some terms with subscripts.
"""
from decimal import Decimal
from pathlib import Path
import json
import re
import unicodedata

ARCHIVE = Path(__file__).resolve().parents[3] / 'data' / 'quant_conferences'


def page_numbers(text):
    for field in text.replace('–', '-').split(','):
        bounds = [int(t) for t in field.split('-')]
        yield from range(bounds[0], bounds[-1] + 1)


def decimals(text, source=False):
    digits = str.maketrans('⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹', '+-0123456789')
    text = re.sub(r'\s*×\s*10([⁺⁻⁰¹²³⁴⁵⁶⁷⁸⁹]+)',
                  lambda m: 'e' + m[1].translate(digits), text)
    text = re.sub(r'(?<=\d)\s*×\s*10−(\d+)', r'e-\1', text)
    # The PDF text stream can lose the exponent shift and multiplication sign.
    text = re.sub(r'\b10−([1234])\b', r'1e-\1', text)
    text = re.sub(r'\s*⇥\s*10(\d+)\b', r'e\1', text)
    text = unicodedata.normalize('NFKC', text).replace('−', '-')
    if source:
        # The PDF can put a space between the exponent marker and its sign.
        text = re.sub(r'(?<=\d)([Ee])\s+([+-])\s*(?=\d)', r'\1\2', text)
    text = re.sub(r'(?<=\d),(?=\d{3}(?!\d))', '', text)
    if source:
        pattern = r'(?<!\d)(?:\d+\.\d+|\.\d+|\d+)(?:[Ee][+\-]?\d+)?'
    else:
        pattern = r'(?<![a-zA-Z.0-9])(?:[0-9]+\.[0-9]+|\.[0-9]+)(?:[Ee][+\-]?\d+)?'
    values = {Decimal(v) for v in re.findall(pattern, text)}
    if source:
        # The R-KV table uses spaces as thousands separators. In some tables
        # the mean and the smaller-font uncertainty share a single text run.
        values.update(Decimal(v.replace(' ', '')) for v in re.findall(
            r'\b\d{1,3} (?:\d{3})\.\d+\b', text))
        values.update(Decimal(v) for v in re.findall(r'\b(\d+\.\d{2})\d\.\d{2}\b', text))
    return values


def check():
    rows = [json.loads(x) for x in (ARCHIVE / 'analysis.jsonl').read_text('utf8').splitlines()]
    problems = []
    n_values = n_refs = 0
    for i, row in enumerate(rows):
        assert row['id'] == i
        text = (ARCHIVE / row['text']).read_text('utf8')
        pages = re.split(r'^---p\. \d+---$', text, flags=re.M)
        for field, page_field in [('mechanism', 'method_pages'), ('experiment','experiment_pages'), ('evidence', 'consulted_pages')]:
            source = ' '.join(pages[p] for p in page_numbers(row[page_field]))
            source = ' '.join(source.split())
            values = decimals(row[field])
            n_values += len(values)
            missing = values - decimals(source, source=True)
            if missing:
                problems.append((i, page_field, sorted(str(v) for v in missing)))
            # Check explicit, numbered references only. A mention may be in the
            # discussion of a table even if the table is printed on another page.
            for label, num in re.findall(r'\b(Table|Figure|Fig\.)\s+(\d+(?:\.\d+)?)', row[field]):
                n_refs += 1
                name = r'(?:Fig\.|Figure)' if label != 'Table' else 'Table'
                if not re.search(r'\b' + name + r'\s*' + re.escape(num) + r'(?!\d)', source, re.I):
                    problems.append((i, page_field, label, num))
    print(f'{len(rows)} papers, {n_values} decimal values within entries, '
          f'{n_refs} numbered references, {len(problems)} unmatched checks.')
    for item in problems:
        print(item)
    return int(bool(problems))


if __name__ == '__main__':
    raise SystemExit(check())
