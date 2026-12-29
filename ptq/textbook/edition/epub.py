"""Build and verify the companion workbook EPUB with Python 3.10+."""

import csv
import io
import re
import uuid
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime, timezone
from html import escape as esc
from pathlib import Path

from bookdata import CHAPTERS

HERE = Path(__file__).resolve().parent
PTQ = HERE.parents[1]
OUT = PTQ.parent / "output/epub/quantization-workbook.epub"
PARTS = {
    "I. One row of weights": CHAPTERS[:3],
    "II. Fitting a network": CHAPTERS[3:6],
    "III. Changing the representation": CHAPTERS[6:10],
    "IV. What runs on the device": CHAPTERS[10:13],
    "V. Deciding what worked": CHAPTERS[13:],
}
APPENDICES = {"project": "Final project", "guide": "Reference", "derivations": "Mathematical appendix"}
SPLITS = ("train", "calibration", "test")
TITLE = "Quantization workbook"
SUBTITLE = "From one byte to the cost of a correct answer"
UID = uuid.uuid5(uuid.NAMESPACE_OID, TITLE + " / " + SUBTITLE)
EPUB = "http://www.idpf.org/2007/ops"
SVG = "http://www.w3.org/2000/svg"
XML = '<?xml version="1.0" encoding="utf-8"?>\n'
TYPE = b"application/epub+zip"
MIME = {".xhtml": "application/xhtml+xml", ".css": "text/css", ".svg": "image/svg+xml"}
assets, headings, sources, titles, programs, corpus = {}, {}, {}, {}, {}, {}
papers, local = {}, {}

CSS = """
body {font-family:serif;line-height:1.48;margin:4% 5%;padding:0;}
section,nav {max-width:38em;margin:0 auto;}
h1,h2,h3 {line-height:1.18;break-after:avoid;page-break-after:avoid;text-align:left;}
h1 {font-size:1.85em;font-weight:normal;margin:.35em 0 .9em;}
h2 {font-size:1.38em;margin:1.6em 0 .6em;font-weight:normal;}
h3,.marker,footer,th,td,nav li {font-family:sans-serif;}
h3 {font-size:1em;margin:1.5em 0 .5em;}
p {margin:.7em 0;text-indent:0;orphans:2;widows:2;}
.marker {text-transform:uppercase;letter-spacing:.08em;font-weight:bold;font-size:.8em;}
.marker,h3,a {color:#006b61;}
a {text-decoration:underline;}
nav ol {list-style:none;padding:0;margin:.45em 0 .9em;}
nav li {margin:.4em 0;text-align:left;}
nav ol ol {padding-left:1em;}
nav li span,nav .part {display:block;margin-top:1.45em;font-weight:bold;color:inherit;}
nav .sections {font-family:serif;font-size:.91em;}
nav .sections li {font-family:serif;}
nav .sections a {color:inherit;}
nav[hidden] {display:none;}
figure {margin:1.3em auto;break-inside:avoid;page-break-inside:avoid;background:white;}
img {display:block;width:100%;height:auto;margin:auto;}
.cover {padding:0;margin:0;text-align:center;}
.cover img {max-height:100vh;object-fit:contain;}
blockquote {margin:1em 0;padding:.1em .75em;border-left:.18em solid #a44020;font-style:italic;}
.equation {font-size:1.05em;text-align:center;margin:1em 0;white-space:pre-wrap;
    line-height:1.4;overflow-wrap:break-word;break-inside:avoid;page-break-inside:avoid;}
table {width:100%;border-collapse:collapse;line-height:1.35;margin:1em 0;font-size:.9em;
    break-inside:avoid;page-break-inside:avoid;}
thead {display:table-header-group;}
tr {break-inside:avoid;page-break-inside:avoid;}
th,td {text-align:left;vertical-align:top;padding:.38em .32em;border-bottom:1px solid #9aaba7;
    hyphens:auto;word-wrap:break-word;overflow-wrap:anywhere;font-variant-numeric:tabular-nums;}
thead th {background:#e6f4ef;color:#143b38;}
tbody th {font-weight:normal;}
.num {text-align:right;}
code {font-family:monospace;font-size:.92em;overflow-wrap:anywhere;}
pre {margin:1.4em 0;white-space:pre-wrap;word-wrap:break-word;overflow-wrap:anywhere;
    line-height:1.32;font-size:.92em;text-align:left;hyphens:none;}
footer {border-top:1px solid #9aaba7;padding-top:.65em;margin:2em 0 0;font-size:.85em;}
.answers {break-before:page;page-break-before:always;}
@media (max-width:30em) {
    body {margin:3%;}
    table {font-size:.82em;}
    th,td {padding:.3em .17em;}
    .wide {font-size:.76em;}
    .wide th,.wide td {padding:.28em .1em;}
    nav ol ol {padding-left:.65em;}
}
@media (prefers-color-scheme:dark) {
    .marker,h3,a {color:#79dacb;}
    thead th {background:#1b443e;color:#f8fffa;}
}
"""


def cover():
    steps = []
    for i in range(4):
        x, y = 120 + i * 240, 1210 - i * 128
        steps.append(f'<path d="M120 {y}H1080" stroke="#c9d7d2" stroke-width="2"/>')
        steps.append(f'<text x="96" y="{y+14}" text-anchor="end" font-size="43">{i-1 if i else "−1"}</text>')
        steps.append(f'<text x="{x+120}" y="1320" text-anchor="middle" font-size="40" '
                     f'font-family="monospace">{i:02b}</text>')
    return XML + f"""<svg xmlns="{SVG}" version="1.1" width="1200" height="1600" viewBox="0 0 1200 1600">
<title>{TITLE}</title><desc>{SUBTITLE}. Four pairs of bits name four levels on a staircase.</desc>
<rect width="1200" height="1600" fill="#faf6eb"/>
<g fill="#143538" font-family="serif">
<text x="95" y="132" font-family="sans-serif" letter-spacing="6" font-size="29" fill="#006b61">LANGUAGE MODELS  /  COMPANION</text>
<path d="M95 180H1105" stroke="#006b61" stroke-width="3"/>
<text x="86" y="365" font-size="150">Quantization</text>
<text x="93" y="500" font-size="126">workbook</text>
<text x="99" y="603" font-style="italic" fill="#9c3d1f" font-size="49">{SUBTITLE}</text>
{''.join(steps)}
<path d="M120 1274 L1080 762" stroke="#aa401e" stroke-width="5"/>
<path d="M120 1210 h240 v-128 h240 v-128 h240 v-128 h240" fill="none" stroke="#007065" stroke-width="10"/>
<path d="M95 1450H1105" stroke="#006b61" stroke-width="3"/>
<text x="95" y="1525" font-size="30" letter-spacing="4" font-family="sans-serif">16 CHAPTERS AND A FINAL PROJECT</text>
</g></svg>"""


def xhtml(title, body, extra=""):
    return XML + f"""<!DOCTYPE html>
<html xmlns="http://www.w3.org/1999/xhtml" xmlns:epub="{EPUB}" lang="en" xml:lang="en">
<head><title>{esc(title)}</title><link rel="stylesheet" type="text/css" href="reader.css"/></head>
<body{extra}>{body}</body></html>"""


def diagram(name, alt):
    # Remove the exporter's external DTD, supply descriptions and keep a light
    # canvas behind labels even when the reading system selects a dark theme.
    ET.register_namespace("", SVG)
    root = ET.parse(HERE / name).getroot()
    for tag in ("title", "desc"):
        for element in root.findall(f"{{{SVG}}}{tag}"):
            root.remove(element)
    for element in root.iter():
        if element.get("transform") == "":
            del element.attrib["transform"]
    root.set("version", "1.1")
    root.insert(0, ET.Element(f"{{{SVG}}}title"))
    root[0].text = alt
    root.insert(1, ET.Element(f"{{{SVG}}}rect", width="100%", height="100%", fill="white"))
    return XML + ET.tostring(root, encoding="unicode")


def paper_links():
    with (PTQ / "inbox/source-index.csv").open(encoding="utf-8-sig") as f:
        ids = {Path(r["original_pdf"]).name: r["arxiv_id"] for r in csv.DictReader(f)}
    # Prefer the archived paper revision so the printed page numbers still apply.
    with (PTQ / "literature_index.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = Path(row["pdf_file"]).name
            if name in ids and row["paper_id"] == "arXiv:" + ids[name]:
                if re.fullmatch(r"v\d+", row["version"]):
                    ids[name] += row["version"]
    return {key: "https://arxiv.org/pdf/" + value for key, value in ids.items()}


REPOS = {
    "gptq": "IST-DASLab/gptq/blob/2d65066eeb06a5c9ff5184d8cebdf33662c67faf",
    "KIVI": "jy-yuan/KIVI/blob/876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6",
}
MARK = re.compile(r"\[([^\]]+)\]\(([^)]+)\)|\x60([^\x60]+)\x60|\*\*(.+?)\*\*|\*([^*]+?)\*|\bChapter (\d+)\b")


def link(href, text):
    return f'<a href="{esc(href)}">{esc(text)}</a>'


def resolve(href):
    path, sep, fragment = href.partition("#")
    suffix = sep + fragment
    if path.startswith("https://") or not path:
        return href
    if path in local:
        return local[path] + suffix
    if path.startswith("../../inbox/pdf/") and Path(path).name in papers:
        return papers[Path(path).name] + suffix
    if path.startswith("../../codebases/"):
        repo, file = path.removeprefix("../../codebases/").split("/", 1)
        if repo in REPOS:
            return f"https://github.com/{REPOS[repo]}/{file}{suffix}"
    # Unbundled research notes and data remain readable citations.
    return None


def inline(text):
    result = []
    pos = 0
    for match in MARK.finditer(text):
        result.append(esc(text[pos:match.start()]))
        label, dest, code, strong, em, number = match.groups()
        if dest:
            href = resolve(dest)
            value = link(href, label) if href else esc(label)
        elif code:
            cmd = re.match(r"python ([\w-]+\.py)\b", code)
            value = link(local[cmd[1]], code) if cmd and cmd[1] in local else esc(code)
            value = "<code>" + value + "</code>"
        elif strong:
            value = f"<strong>{inline(strong)}</strong>"
        elif em:
            value = f"<em>{inline(em)}</em>"
        elif 1 <= int(number) <= len(CHAPTERS):
            value = link(CHAPTERS[int(number)-1] + ".xhtml", match[0])
        else:
            value = esc(match[0])
        result.append(value)
        pos = match.end()
    return "".join(result) + esc(text[pos:])


def table(block):
    rows = [[c.strip() for c in row.strip().strip("|").split("|")] for row in block.splitlines()]
    head, align, *data = rows
    assert len(head) == len(align) and all(len(row) == len(head) for row in data), block

    def cells(row, header=False):
        values = []
        for i, cell in enumerate(row):
            tag = "th" if header or i == 0 else "td"
            attr = ' scope="col"' if header else ' scope="row"' if i == 0 else ""
            if align[i].endswith(":"):
                attr += ' class="num"'
            values.append(f"<{tag}{attr}>{inline(cell)}</{tag}>")
        return "<tr>" + "".join(values) + "</tr>"

    attr = ' class="wide"' if len(head) > 5 else ""
    return (f"<table{attr}><thead>{cells(head, True)}</thead><tbody>" +
            "".join(cells(row) for row in data) + "</tbody></table>")


def render(name, marker, next_page):
    text = re.sub(r"<!--.*?-->", "", sources[name], flags=re.S)
    blocks = re.split(r"\n\s*\n", text.strip())
    assert blocks[0] == "# " + titles[name]
    title = titles[name]
    role = "chapter" if name in CHAPTERS else "appendix"
    out = [f'<section epub:type="{role}"><p class="marker" id="part">{esc(marker)}</p><h1>{esc(title)}</h1>']
    toc, used = [], set()
    for block in blocks[1:]:
        block = block.strip()
        if re.fullmatch(r"\[(Back to|Book plan|Return to).*?\]\(README.md\)", block):
            continue
        if h := re.fullmatch(r"(#{2,3}) (.+)", block):
            depth, label = len(h[1]), h[2]
            slug = re.sub(r"[^\w -]", "", label.lower()).replace(" ", "-")
            anchor = slug
            i = 1
            while anchor in used:
                anchor = f"{slug}-{i}"
                i += 1
            used.add(anchor)
            toc.append((depth, label, name + ".xhtml#" + anchor))
            attr = ' class="answers"' if label == "Solutions" else ""
            out.append(f'<h{depth} id="{esc(anchor)}"{attr}>{inline(label)}</h{depth}>')
        elif img := re.fullmatch(r"!\[([^\]]+)\]\(([\w-]+\.svg)\)", block):
            alt, file = img.groups()
            assets[file] = diagram(file, alt)
            out.append(f'<figure><img src="{file}" alt="{esc(alt)}"/></figure>')
        elif block.startswith("|"):
            out.append(table(block))
        elif block.startswith("> "):
            content = block[2:]
            if content.startswith(("“", '"')):
                out.append(f"<blockquote><p>{inline(content)}</p></blockquote>")
            else:
                out.append(f'<p class="equation">{inline(content)}</p>')
        elif block.startswith("- "):
            out.append("<ul>" + "".join(f"<li>{inline(line[2:])}</li>" for line in block.splitlines()) + "</ul>")
        else:
            out.append(f"<p>{inline(block)}</p>")
    refs = [link("contents.xhtml", "Contents")]
    if name in programs:
        refs.append(link("lab-" + name + ".xhtml", "Python listing"))
    if next_page:
        refs.append(link(next_page + ".xhtml", "Next · " + titles[next_page]))
    out.append("<footer>" + " · ".join(refs) + "</footer></section>")
    return xhtml(title, "\n".join(out)), toc


def chapter_list(name, number=None):
    label = (str(number) + ". " if number else "") + titles[name]
    lines = ["<li>" + link(name + ".xhtml", label)]
    depth = 1
    for level, section, url in headings[name]:
        if level > depth:
            assert level == depth + 1
            lines.append('<ol class="sections">')
        else:
            lines.append("</li>" + "</ol></li>" * (depth - level))
        lines.append("<li>" + link(url, section))
        depth = level
    return "".join(lines) + "</li></ol>" * (depth - 1) + "</li>"


def navigation(extras):
    lines = ['<nav epub:type="toc" id="toc"><h1>Contents</h1><ol>',
             '<li><a href="preface.xhtml">A question about one bit</a></li>',
             '<li><a href="chapters.xhtml">Chapter list</a></li>']
    for part, group in PARTS.items():
        lines.append(f'<li><a class="part" href="{group[0]}.xhtml#part">{esc(part)}</a><ol>')
        for name in group:
            lines.append(chapter_list(name, CHAPTERS.index(name) + 1))
        lines.append("</ol></li>")
    for name in extras:
        lines.append(chapter_list(name))
    lines.append('<li><a class="part" href="lab-one-byte.xhtml#listings">Python listings</a><ol>')
    for name, file in programs.items():
        where = f"Chapter {CHAPTERS.index(name)+1}" if name in CHAPTERS else APPENDICES[name]
        lines.append(f'<li>{link("lab-" + name + ".xhtml", where + " · " + file.name)}</li>')
    lines.append("</ol></li>")
    if corpus:
        lines.append('<li><a class="part" href="data-train.xhtml#corpus">Final project data</a><ol>')
        for file in corpus:
            lines.append(f'<li>{link(local[file], file)}</li>')
        lines.append("</ol></li>")
    lines.append("""</ol></nav>
<nav epub:type="landmarks" hidden="hidden"><h2>Reading landmarks</h2><ol>
<li><a epub:type="cover" href="cover.xhtml">Cover</a></li>
<li><a epub:type="toc" href="contents.xhtml">Contents</a></li>
<li><a epub:type="bodymatter" href="one-byte.xhtml">First chapter</a></li>
</ol></nav>""")
    return xhtml("Contents", "\n".join(lines))


def quick_list(extras):
    """Keep the full navigation tree available without paging through it on every device."""
    lines = ['<nav><h1>Chapters</h1><p><a href="contents.xhtml">Browse every section and Python listing</a></p><ol>']
    for part, group in PARTS.items():
        lines.append(f"<li><span>{esc(part)}</span><ol>")
        for name in group:
            label = f"{CHAPTERS.index(name)+1}. {titles[name]}"
            lines.append(f'<li>{link(name + ".xhtml", label)}</li>')
        lines.append("</ol></li>")
    if extras:
        lines.append("<li><span>Further study</span><ol>")
        for name in extras:
            lines.append(f'<li>{link(name + ".xhtml", titles[name])}</li>')
        lines.append("</ol></li>")
    lines.append("</ol></nav>")
    return xhtml("Chapter list", "\n".join(lines))


def preface():
    head = re.split(r"\n## ", (HERE / "README.md").read_text(encoding="utf-8"), 1)[0]
    paras = [f"<p>{inline(p)}</p>" for p in head.strip().split("\n\n")[2:]
             if p and "](" not in p and not p.startswith(("#", "<", "|"))]
    return xhtml("A question about one bit", f"""<section epub:type="preface">
<p class="marker">{TITLE}</p><h1>A question about one bit</h1>
{''.join(paras)}
<h2>Using the workbook</h2>
<p>Make a prediction before you read the next calculation. The problems at the end of each chapter
give you a chance to change the assumptions. Worked solutions follow on a new page.</p>
<p>The diagrams and Python listings travel with the book. Follow a program link to read its
source. To run an example, copy the listing into a plain text file with the name shown and use
Python 3.10 or later. Links to research papers and public repositories need an internet connection.</p>
<p><a href="one-byte.xhtml">Begin with the first byte</a> · <a href="chapters.xhtml">Chapters</a></p>
</section>""")


def package(spine, modified):
    manifest, refs, item_ids = [], [], {}
    for i, file in enumerate(assets):
        item_ids[file] = f"r{i}"
        kind = MIME[Path(file).suffix]
        props = {"cover.svg": ' properties="cover-image"', "contents.xhtml": ' properties="nav"'}.get(file, "")
        manifest.append(f'<item id="r{i}" href="{file}" media-type="{kind}"{props}/>')
    for file in spine:
        attr = ' linear="no"' if file.startswith("data-") or file == "contents.xhtml" else ""
        refs.append(f'<itemref idref="{item_ids[file]}"{attr}/>')
    return XML + f"""<package xmlns="http://www.idpf.org/2007/opf" version="3.0" unique-identifier="uid" xml:lang="en">
<metadata xmlns:dc="http://purl.org/dc/elements/1.1/">
<dc:identifier id="uid">urn:uuid:{UID}</dc:identifier>
<dc:title id="title">{TITLE}</dc:title><meta refines="#title" property="title-type">main</meta>
<dc:title id="subtitle">{SUBTITLE}</dc:title><meta refines="#subtitle" property="title-type">subtitle</meta>
<dc:language>en</dc:language><dc:subject>Neural network quantization</dc:subject>
<meta property="dcterms:modified">{modified}</meta>
<meta property="schema:accessMode">textual</meta><meta property="schema:accessMode">visual</meta>
<meta property="schema:accessibilityFeature">tableOfContents</meta>
<meta property="schema:accessibilityFeature">structuralNavigation</meta>
<meta property="schema:accessibilityFeature">alternativeText</meta>
<meta property="schema:accessibilitySummary">Reflowable text with nested navigation, text alternatives for diagrams, table headers and selectable formulas.</meta>
</metadata>
<manifest>{''.join(manifest)}</manifest><spine>{''.join(refs)}</spine></package>"""


def verify(data):
    """Check the bytes a reader receives. All documents and fragments must resolve."""
    with zipfile.ZipFile(io.BytesIO(data)) as book:
        first = book.infolist()[0]
        assert first.filename == "mimetype" and first.compress_type == 0 and not first.extra
        assert book.read("mimetype") == TYPE and book.testzip() is None
        index = ET.fromstring(book.read("META-INF/container.xml"))
        package_path = index.find(".//{*}rootfile").attrib["full-path"]
        opf = ET.fromstring(book.read(package_path))
        manifest = {i.get("id"): i.get("href") for i in opf.findall(".//{*}item")}
        assert set(manifest.values()) == set(assets)
        docs = {manifest[ref.get("idref")] for ref in opf.findall(".//{*}itemref")}
        assert docs == {name for name in assets if name.endswith(".xhtml")}
        roots = {f: ET.fromstring(book.read("EPUB/" + f)) for f in assets if f.endswith((".svg", ".xhtml"))}
        ids = {}
        for f, root in roots.items():
            anchors = [e.get("id") for e in root.iter() if e.get("id")]
            assert len(set(anchors)) == len(anchors), f
            ids[f] = set(anchors)
        for f, root in roots.items():
            for node in root.iter():
                assert not node.tag.endswith("}script")
                if node.tag.endswith("}img"):
                    assert node.get("alt") and node.get("src") in roots
                for field in ("href", "src"):
                    url = node.get(field)
                    if not url:
                        continue
                    if url.startswith("https://"):
                        assert node.tag.endswith("}a")
                        continue
                    dest, _, fragment = url.partition("#")
                    assert (dest or f) in assets, (f, url)
                    assert not fragment or fragment in ids[dest or f], (f, url)
        targets = {el.get("href") for el in roots["contents.xhtml"].findall(".//{*}a")}
        assert docs <= targets
        for sections in headings.values():
            assert all(url in targets for _, _, url in sections)
        for name, file in programs.items():
            assert roots["lab-" + name + ".xhtml"].find(".//{*}pre/{*}code").text == file.read_text(encoding="utf-8")
        for file, data in corpus.items():
            assert roots[local[file]].find(".//{*}pre").text == data


def build():
    for index in (assets, headings, sources, titles, programs, corpus, papers, local):
        index.clear()
    papers.update(paper_links())
    local["README.md"] = "chapters.xhtml"
    extras = [name for name in APPENDICES if (HERE / (name + ".md")).exists()]
    order = CHAPTERS + extras
    for name in order:
        sources[name] = (HERE / (name + ".md")).read_text(encoding="utf-8")
        titles[name] = sources[name].splitlines()[0].removeprefix("# ")
        local[name + ".md"] = name + ".xhtml"
        program = HERE / (name.replace("-", "_") + ".py")
        if program.is_file():
            programs[name] = program
            local[program.name] = "lab-" + name + ".xhtml"
    if "project" in programs:
        for part in SPLITS:
            file = f"corpus/{part}.txt"
            corpus[file] = (HERE / file).read_text(encoding="utf-8")
            local[file] = f"data-{part}.xhtml"
    assets["reader.css"] = CSS
    assets["cover.svg"] = cover()
    assets["cover.xhtml"] = xhtml(TITLE, f'<img src="cover.svg" alt="{TITLE}. {SUBTITLE}."/>',
                                  ' class="cover" epub:type="cover"')
    assets["preface.xhtml"] = preface()
    assets["chapters.xhtml"] = quick_list(extras)
    spine = ["cover.xhtml", "preface.xhtml", "chapters.xhtml"]
    for i, name in enumerate(order):
        marker = f"Chapter {i + 1}" if name in CHAPTERS else APPENDICES[name]
        file = name + ".xhtml"
        assets[file], headings[name] = render(name, marker, order[i+1] if i+1 < len(order) else None)
        spine.append(file)
    assets["contents.xhtml"] = navigation(extras)
    for name, source in programs.items():
        file = "lab-" + name + ".xhtml"
        data_note = ""
        if name == "project":
            data_note = ("<p>Beside this program, create a folder called <code>corpus</code>. "
                         "Save the following three listings as plain text, preserving the line breaks.</p><ul>"
                         + "".join(f"<li>{link(local[path], path)}</li>" for path in corpus) + "</ul>")
        assets[file] = xhtml(source.name, f"""<section epub:type="appendix">
<p class="marker" id="listings">Python listing</p><h1>{source.name}</h1>
<p>For {link(name + '.xhtml', titles[name])}</p>
{data_note}
<pre><code>{esc(source.read_text(encoding='utf-8'))}</code></pre>
<footer>{link(name + '.xhtml', 'Return to the text')} · {link('contents.xhtml', 'Contents')}</footer></section>""")
        spine.append(file)
    for path, data in corpus.items():
        file = local[path]
        assets[file] = xhtml(path, f"""<section epub:type="appendix"><p class="marker" id="corpus">Final project data</p>
<h1>{path}</h1><p>{len(data.splitlines())} lines of text for <a href="lab-project.xhtml">project.py</a>.</p>
<pre>{esc(data)}</pre><footer><a href="lab-project.xhtml">Return to project.py</a></footer></section>""")
        spine.append(file)
    spine.append("contents.xhtml")
    stamp = max(p.stat().st_mtime for p in HERE.iterdir() if p.suffix in (".md", ".svg", ".py"))
    modified = datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    files = {"mimetype": TYPE, "META-INF/container.xml": XML + """<container version="1.0"
 xmlns="urn:oasis:names:tc:opendocument:xmlns:container"><rootfiles>
<rootfile full-path="EPUB/package.opf" media-type="application/oebps-package+xml"/>
</rootfiles></container>""", "EPUB/package.opf": package(spine, modified)}
    files.update({"EPUB/" + name: text for name, text in assets.items()})
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w") as archive:
        for name, text in files.items():
            kind = zipfile.ZIP_STORED if name == "mimetype" else zipfile.ZIP_DEFLATED
            archive.writestr(zipfile.ZipInfo(name), text, compress_type=kind, compresslevel=9)
    data = memory.getvalue()
    verify(data)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_bytes(data)
    print(f"Verified {len(CHAPTERS)} chapters, {len(extras)} supplements, {len(programs)} Python listings, "
          f"{sum(f.endswith('.svg') for f in assets)-1} diagrams and {len(data):,} bytes in {OUT}")


if __name__ == "__main__":
    build()
