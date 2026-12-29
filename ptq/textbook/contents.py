"""Check the two book outlines and compile their Markdown and offline tables of contents.

Run 'python -B ptq/textbook/contents.py'. Inputs are the numbered topic files under
post-training/ and qat-finetuning/ and the short findings in iclr-index.csv. This uses the standard library.
"""
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from html import escape
import csv
import json
import re

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1] / 'output'
BOOKS = [
    ("post-training", "Post-Training Quantization", "I", {
        1: "Quantizing a pretrained model",
        4: "Error correction",
        6: "Weight representations",
        10: "Transformer components",
        13: "Reasoning and evaluation"
    }, 14),
    ("qat-finetuning", "Quantization-Aware Training and Fine-Tuning", "II", {
        1: "Quantization-aware training",
        6: "Fine-tuning quantized models"
    }, 9),
]
SHORT = {
    "On the Impact of Calibration Data in Post-training Quantization and Pruning": "Williams & Aletras",
    "Self-calibration for Language Model Quantization and Pruning": "Self-calibration",
    "Bengio, Léonard and Courville, Estimating or Propagating Gradients Through Stochastic Neurons": "Bengio et al. on the STE",
    "Distilling the Knowledge in a Neural Network": "Hinton et al. on distillation",
    "Softmax Bias Correction for Quantized Generative Models": "Softmax bias correction",
    "Learned Step Size Quantization": "LSQ",
    "Optimal Brain Compression": "OBC",
    "Quantized Reasoning Models Think They Need to Think Longer, but They Do Not": "Quantized Reasoning Models Think Longer",
    "A Comprehensive Evaluation of Quantization Strategies for Large Language Models": "Quantization Strategies",
    "Evaluating Quantized Large Language Models": "Evaluating Quantized LLMs",
    "How Does Quantization Affect Multilingual LLMs?": "Multilingual LLMs",
    "Direct Quantized Training with Stochastic Rounding": "Direct quantized training",
}
def identifier(url):
    return re.sub(r"v\d+$","",url.removeprefix("https://arxiv.org/abs/"))

def render_template(name):
    page=(HERE/name).read_text('utf8')
    return (page.replace('@CASE_STYLE@',(HERE/'case.css').read_text('utf8'))
                .replace('@CASE_RENDERER@',(HERE/'case.js').read_text('utf8')))

def read_book(desc):
    folder,title,volume,parts,size = desc
    records=HERE/'main-conference/book-entries.json'
    studies=defaultdict(list)
    if records.exists():
        for row in json.loads(records.read_text('utf8')):
            if row['chapter'].startswith('p' if volume=='I' else 't'):
                studies[int(row['chapter'][1:])].append(dict(**row,label=row['title'],kind='Conference paper',topic=''))
    files = sorted((HERE/folder).glob("[0-9][0-9]-*.md"))
    assert len(files)==size, (folder,len(files))
    chapters = []
    for n,p in enumerate(files,1):
        assert p.name.startswith(f"{n:02d}-"),p
        if n in parts: part=parts[n]
        source=p.read_text("utf-8").strip()
        block=re.search(r'<!-- CONFERENCE CHAPTERS -->(.*?)<!-- END CONFERENCE CHAPTERS -->',source,re.S)
        if block:
            assert len(re.findall(r'^#### ',block[1],re.M))==len(studies[n]),p
            source=source[:block.start()]+source[block.end():]
        assert source.startswith("# "),p
        head,core,methods,fw=re.split(r"\n## (?:Core|Methods|Future work)\n",source)
        assert head.count("\n")<=1, head
        negatives=[]
        if "\n## Negative results\n" in methods:
            methods,cases=methods.split("\n## Negative results\n")
            assert cases.strip().startswith("### "),p
            for case in re.split("^### ",cases,flags=re.M)[1:]:
                label,body=case.strip().split("\n",1)
                assert len(body.split())>=45 and re.search(r"\[.+?\]\(https://[^\s)]+\)",body),(p,label)
                if 'ICLR 2027 · rejected submission' in body:
                    forum=re.search(r'rejected submission\]\(https://openreview.net/forum\?id=(\w+)\)',body)[1]
                    quote=re.findall(r'^> “(.*?)”\n>\n> \[Reviewer \w+ · (?:Official review|Follow-up)\]\(https://openreview.net/forum\?id=(\w+)&noteId=\w+\)',body,re.M)
                    assert len(quote)==1 and quote[0][1]==forum and quote[0][0].count('**')==2,(p,label)
                negatives.append(dict(label=label,body=body.strip(),kind="Negative result",topic=""))
        texts=[]
        byid=set()
        for kind,section in [("Core",core),("Methods",methods)]:
            topic=""
            for line in section.strip().splitlines():
                if not line.strip():continue
                if line.startswith("### "):
                    topic=line[4:]
                    continue
                m=re.fullmatch(r"- \[([^\]]+)\]\((https://[^\s)]+)\) — (.+)",line)
                assert m,(p,line)
                name,url,body=m.groups()
                pid=identifier(url)
                assert pid not in byid,(p,pid)
                byid.add(pid)
                short=re.sub(r' \(\d{4}\)$','',name)
                assert "(20" in name and len(body)>60,name
                # GitHub points to Markdown. The downloaded reader opens the same
                # record by its paper identifier in the searchable offline index.
                trace=re.search(r' · \[([^\]]+)\]\(\.\./\.\./(?:repository-walkthroughs|preview-eight-new-prompt)/[^)]+\.md\)$',body)
                if trace:
                    body=body[:trace.start()]
                item=dict(label=name,link=url,pid=pid,short=SHORT.get(short,short),topic=topic,body=body,kind=kind)
                if trace:
                    item['trace']=trace[1]
                texts.append(item)
        questions=[]
        for q in re.split("^### ",fw,flags=re.M)[1:]:
            line,body=q.strip().split("\n",1)
            assert line.endswith("?") and len(body.split())>=40, (line,body)
            questions.append(dict(label=line,body=body.strip(),kind="Future work",topic=""))
        a=[t for t in texts if t["kind"]=="Core"]
        b=[t for t in texts if t["kind"]=="Methods"]
        assert 2<=len(a)<=4 and len(b)>=len(a)*2 and len(questions)>=8,p
        chapters.append(dict(n=n,id=p.stem,title=head.strip()[2:],part=part,core=a,methods=b,negatives=negatives,questions=questions))
        chapters[-1]['studies']=studies[n]
    return dict(folder=folder,title=title,volume=volume,parts=parts,chapters=chapters)

def all_sources(book):
    index=defaultdict(list)
    for c in book["chapters"]:
        for x in c['core']+c['methods']:
            index[x["pid"]].append((c,x))
    return index

def summary(book):
    chapters=book['chapters']
    a,b,c=[sum(len(ch[k]) for ch in chapters) for k in ['core','methods','questions']]
    cases=sum(len(ch["negatives"]) for ch in chapters)
    total=sum(len(ch["studies"]) for ch in chapters)
    return f"{len(chapters)} chapters · {total} conference papers · {len(all_sources(book))} core and methods sources · {cases} negative results · {c} research questions",a,b,c

def md_contents(book,other,both):
    source=HERE/book["folder"]
    info,a,b,q=summary(book)
    lines=[f'# {book["title"]}',f'**{info}**',
           f'[Search the contents](../../../output/{book["folder"]}.html) · [Papers in both books](../shared-papers.md) · [{other["title"]}](../{other["folder"]}/README.md)',
           f'[Negative results in this book](../../../output/{book["folder"]}.html#negatives) · [Cases from both books](../negative-results.md)',
           'The **Core** lists proposed seminal papers. **Methods** follows later branches of the literature. **Negative results** traces promising ideas to the conditions where the evidence changes. Each case links its own sources. **Future work** suggests experiments and competing explanations. An entry does not establish novelty.']
    for c in book["chapters"]:
        path=c['id']+'.md'
        if c["n"] in book["parts"]:
            lines.extend(['## '+c["part"],'| Chapter | Core papers | Methods | Conference papers | Negative results | Future work |\n| --- | --- | ---: | ---: | ---: | ---: |'])
        names=', '.join(x['short'] for x in c["core"])
        count=len(c["negatives"])
        cases=f'[{count}]({path}#negative-results)' if count else '—'
        lines[-1]+=f'\n| [{c["n"]}. {c["title"]}]({path}) | [{names}]({path}#core) | [{len(c["methods"])} papers]({path}#methods) | [{len(c["studies"])} studies]({path}#conference-papers) | {cases} | [{len(c["questions"])} questions]({path}#future-work) |'
    lines.extend(["## Research questions by chapter","[Open the complete list](questions.md) · [Browse the source register](sources.csv)"])
    for c in book["chapters"]:
        lines.append(f'**[{c["n"]}. {c["title"]}]({c["id"]}.md#future-work)** {c["questions"][0]["label"]}')
    lines+=["## Scope of the outline","The counts refer to planned topics and readings. A paper can appear in several chapters when it answers different questions. Years generally follow the first preprint. A recent preprint is a research lead, not evidence of consensus."]
    (source/'README.md').write_text("\n\n".join(lines)+'\n',encoding='utf8')
    lines=['# Research questions',f'[{book["title"]}](README.md)']
    for c in book["chapters"]:
        lines.append(f'## [{c["n"]}. {c["title"]}]({c["id"]}.md#future-work)')
        lines.append('\n'.join(f'{i}. {q["label"]}' for i,q in enumerate(c['questions'],1)))
    (source/'questions.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    with (source/'sources.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f)
        w.writerow(('Chapter','Subject','Section','Theme','Source','URL','In both books','Contribution'))
        for c in book['chapters']:
            for t in c['core']+c['methods']:
                w.writerow((c['n'],c['title'],t['kind'],t['topic'],t['label'],t['link'],'yes' if t['pid'] in both else 'no',t['body']))

def shared(books,indices,both):
    lines=["# Papers in both books",f'[{books[0]["title"]}](post-training/README.md) · [{books[1]["title"]}](qat-finetuning/README.md)',
           f'{len(both)} sources appear in both outlines. Each entry gives the question the paper informs in each book.']
    for pid in sorted(both):
        t=indices[0][pid][0][1]
        lines.append(f'## [{t["label"]}]({t["link"]})')
        for book,idx in zip(books,indices):
            for c,t in idx[pid]:
                sec=t['kind'].lower()
                lines.append(f'**[Book {book["volume"]} · {c["n"]}. {c["title"]}]({book["folder"]}/{c["id"]}.md#{sec})** {t["body"]}')
    (HERE/'shared-papers.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')

def negative_results(books):
    lines=["# Negative results in quantization",
           "A model can predict the next word almost as well as before and still forget a fact from earlier in the conversation. Which test would catch that? Each case shows where a promising idea fell short and suggests a way to check it.",
           "[Read the ICLR reviews](../../output/negative-results.html#iclr)",
           "ICLR quotations reproduce excerpts from the linked reviews and reviewer follow-ups. Bold emphasis is added. Some reviewers asked for tests that the authors reported later. The surrounding text gives the results and our interpretation. [Review archive](https://huggingface.co/datasets/nielsr/iclr-2027-reviews/tree/9327bcfeb5c759588e93a604557e80a186d9e612) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)",
           "[Filter by venue across both books](../../output/negative-results.html) · "+" · ".join(f'[{b["title"]}](../../output/{b["folder"]}.html#negatives)' for b in books)]
    with (HERE/'iclr-index.csv').open(encoding='utf8',newline='') as file:
        snapshots={x['forum']:x for x in csv.DictReader(file)}
    start=len(lines)
    entries=[]
    for b in books:
        lines.append(f'## Book {b["volume"]} · {b["title"]}')
        for c in b['chapters']:
            if not c['negatives']:continue
            lines.append(f'### [{c["n"]}. {c["title"]}]({b["folder"]}/{c["id"]}.md#negative-results)')
            for case in c['negatives']:
                lines.extend(['#### '+case["label"],case["body"]])
                source=re.search(r'\b(?:ICML|NeurIPS|ICLR|EMNLP) 20\d\d\b',case['body'])
                venue=source[0] if source else 'Preprint'
                if "rejected" in case["body"]:
                    venue+=" · Rejected submission"
                entries.append(dict(volume=b["volume"],folder=b["folder"],chapter=c["n"],
                                    title=c["title"],venue=venue,label=case["label"],body=case["body"]))
                if venue.startswith('ICLR') and 'Rejected submission' in venue:
                    forum=re.search(r'rejected submission\]\(https://openreview.net/forum\?id=(\w+)',case['body'])[1]
                    brief=snapshots.pop(forum)
                    brief['group']=re.search(r'^\*\*Primary benchmark\*\* · (.+?) · ',case['body'],re.M)[1]
                    entries[-1]['brief']=brief
    if snapshots:
        raise ValueError(f'Unmatched ICLR cases: {list(snapshots)}')
    table=['| Primary benchmark | Idea | Model in the comparison | What changed the conclusion? |','| --- | --- | --- | --- |']
    for r in sorted((x['brief'] for x in entries if 'brief' in x),key=lambda x:(x['group'],x['method'])):
        table.append(f"| {r['group']} | [{r['method']}](../../output/negative-results.html#iclr/{r['forum']}) | {r['model']} | {r['finding']} |")
    lines[start:start]=['## ICLR results by benchmark',
        'Follow the method link to see the reviewer’s words and the numerical comparison. We inferred the primary benchmark and secondary checks from each paper. Weight estimates count only parameter codes before overhead. A rejected submission can contain useful positive results, and a reviewer’s concern alone cannot explain the decision.',
        '\n'.join(table)]
    (HERE/'negative-results.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    template=render_template('negative-results.html.in')
    (OUT/'negative-results.html').write_text(template.replace('@CASES@',json.dumps(entries,ensure_ascii=False).replace('</','<\\/')),'utf8')

def build():
    OUT.mkdir(exist_ok=True)
    books=[read_book(b) for b in BOOKS]
    indices=[all_sources(b) for b in books]
    both=set(indices[0])&set(indices[1])
    print('Shared',len(both),'Union',len(set(indices[0])|set(indices[1])))
    shared(books,indices,both)
    negative_results(books)
    for i,b in enumerate(books):
        print(b['folder'],summary(b))
        other=books[1-i]
        md_contents(b,other,both)
        cross={k:[dict(n=c["n"],name=c["title"],body=t["body"],kind=t["kind"]) for c,t in indices[1-i][k]] for k in sorted(both)}
        data=dict(**b,info=summary(b)[0],shared=cross,other=other['folder'],otherTitle=other['title'])
        template=render_template('contents.html.in')
        page=template.replace("@TITLE@",escape(b["title"])).replace("@BOOK@",json.dumps(data,ensure_ascii=False).replace("</","<\\/"))
        (OUT/(b["folder"]+".html")).write_text(page,'utf8')
    with ZipFile(OUT/'quantization-contents.zip','w',ZIP_DEFLATED,compresslevel=9) as z:
        index=OUT.parent/'paper-index.html'
        if index.exists():
            z.write(index,'paper-index.html')
            for folder in ('repository-walkthroughs','preview-eight-new-prompt'):
                for source in sorted((HERE.parent/folder).rglob('*')):
                    if source.is_file() and source.suffix in ('.md','.py','.tsv'):
                        z.write(source,source.relative_to(OUT.parent))
        for b in books:
            path=OUT/(b["folder"]+".html")
            z.write(path,path.relative_to(HERE.parents[1]))
            for p in sorted((HERE/b["folder"]).glob("*")):
                if p.suffix in ('.csv','.md'):
                    z.write(p,p.relative_to(HERE.parents[1]))
        z.write(OUT/'negative-results.html','output/negative-results.html')
        if (OUT/'main-conference.html').is_file():
            # The portable edition has the text and published source links.
            # The separate 1.7 GB archive of local manuscripts stays in the workspace.
            reader=(OUT/'main-conference.html').read_text('utf8')
            reader=re.sub(r'<a (?:class="offline" )?href="\.\./data/quant_conferences/[^"]+">[^<]+</a>', '', reader)
            reader=reader.replace('The local PDF link opens the archived copy in the library.', 'The page links open the published papers online.')
            z.writestr('output/main-conference.html',reader)
            for p in [OUT/'pdf/main-conference.pdf',*(HERE/'main-conference').rglob('*')]:
                if p.is_file() and p.suffix!='.pyc': z.write(p,p.relative_to(HERE.parents[1]))
            library=HERE.parents[1]/'data/quant_conferences'
            for p in [library/'analysis.jsonl',library/'manifest.jsonl',*(library/'procedures').glob('*.jsonl'),*(library/'experiments').glob('*.jsonl')]:
                if p.is_file(): z.write(p,p.relative_to(HERE.parents[1]))
        for n in ('contents.py','contents.html.in','case.css','case.js','negative-results.html.in','print-cases.cjs','iclr-index.csv','shared-papers.md','negative-results.md'):
            p=HERE/n
            z.write(p,p.relative_to(HERE.parents[1]))
        z.writestr('README.txt','Open output/main-conference.html to read the 469 published ICML and NeurIPS studies, output/negative-results.html to browse the cases or choose output/post-training.html or output/qat-finetuning.html for the full outlines. Edit a numbered Markdown file and run python ptq/textbook/contents.py with Python 3.10 or newer to regenerate the three readers. To print the case companion separately, install Playwright and Chrome and run node ptq/textbook/print-cases.cjs. Research questions are proposals. Use the linked papers to check specific results.\n')

if __name__=='__main__':build()
