"""Compile manuscript readings into the textbook and a standalone, printable edition."""
from pathlib import Path
from collections import Counter, defaultdict
from html import escape as esc
import csv, json, re
from statistics import median
D = Path(__file__).resolve().parent
BOOK = D.parent
ROOT = BOOK.parents[1]
SITE = ROOT / 'output'
LIB = ROOT / 'data/quant_conferences'
VOLUMES = {'p': ('I', 'Post-Training Quantization', 'post-training'),
           't': ('II', 'Quantization-Aware Training and Fine-Tuning', 'qat-finetuning'),
           'a': ('A', 'Related studies', 'appendix')}
FIELDS = ('method','experiment','reported','interpretation')
MARKER = '<!-- CONFERENCE CHAPTERS -->'
END = '<!-- END CONFERENCE CHAPTERS -->'
def read(path):
    return [json.loads(line) for line in path.read_text('utf8').splitlines() if line.strip()]

def pages(span,limit):
    for chunk in span.replace('–','-').split(','):
        bounds=list(map(int,chunk.split('-')))
        assert 1<=len(bounds)<=2 and 1<=bounds[0]<=bounds[-1]<=limit,(span,limit)
        yield from range(bounds[0],bounds[-1]+1)

def sources():
    roster = {v["id"]:v for v in csv.DictReader((D/'placement.csv').read_text('utf-8-sig').splitlines())}
    assert set(roster)=={f'Q{i:03d}' for i in range(469)}
    items={}
    for r in read(LIB/'analysis.jsonl'):
        key=f"Q{r['id']:03d}"
        items[key]=dict(forum_id=key,title=r['cover_title'],authors=r['authors'],byline_basis='Proceedings',
                        venue=r['venue'],year=r['year'],paper_url=r['pdf_url'],publication=r['url'],
                        review=r['openreview_url'],pages=r['pages'],source='data/quant_conferences/'+r['text'],
                        method=r['mechanism'],experiment=r['experiment'],reported=r['evidence'],
                        interpretation=r['interpretation'],method_pages=r['method_pages'],
                        experiment_pages=r['experiment_pages'],result_pages=r['consulted_pages'],
                        quotes=r['quotes'],local=r['pdf'])
    assert set(items)==set(roster)
    assert Counter(r['venue'] for r in items.values())=={'ICML':264,'NeurIPS':205}
    assert len({r['paper_url'] for r in items.values()})==469
    if (D/'additional-evidence.jsonl').exists():
        for extra in read(D/'additional-evidence.jsonl'):
            x=items[extra['id']]
            assert 'additional' not in x
            x['additional']=extra['text']
            x['additional_pages']=extra['pages']
    for k,r in items.items():
        r['main']=not roster[k]['chapter'].startswith('a')
        for kind in ['method','experiment','result']+(['additional'] if 'additional' in r else []):
            assert list(pages(r[kind+'_pages'],r['pages'])),k
        assert all(r[x].strip() for x in FIELDS),k
        assert all('~' not in r[x] and '|' not in r[x] for x in FIELDS),k
        assert '\n\n' in r['method'],k
        r['words']=sum(len(r[field].split()) for field in (*FIELDS,'additional') if field in r)
    return items

def byline(r):
    return r['authors']

def blocks(r):
    yield 'method','What the paper does',r['method'],r['method_pages']
    yield 'experiment','How the authors studied it',r['experiment'],r['experiment_pages']
    yield 'reported','Reported results',r['reported'],r['result_pages']
    if 'additional' in r:
        yield 'additional','Further evidence',r['additional'],r['additional_pages']
    for q in r['quotes']:
        yield 'quote','From the paper','“'+q['text']+'”',str(q['page'])
    yield 'interpretation','Our interpretation of the idea',r['interpretation'],''

def refs(r,span):
    if not span:return []
    return [(('p. ' if span.strip().isdigit() else 'pp. ')+span.strip(),r['paper_url'].split('#')[0]+'#page='+re.search(r'\d+',span)[0])
            for span in span.split(',')]

def links(r):
    yield 'Paper',r['paper_url']
    yield 'Proceedings',r['publication']
    if r.get('review'):yield 'OpenReview',r['review']

def md(r):
    def a(s,url):return f'[{s}]({url})'
    lines=[f"#### {r['section']} · {r['title']}",f"**{r['venue']} {r['year']} · #{r['forum_id'][1:]}** · {byline(r)}",
           ' · '.join(a(*v) for v in links(r))]
    for kind,title,body,span in blocks(r):
        loc=' · '.join(a(*v) for v in refs(r,span))
        lines.append('##### '+title+('  ·  '+loc if loc else ''))
        lines.append(('> ' if kind=='quote' else '')+body)
    return '\n\n'.join(lines)

def html(r):
    def a(label,url):return '<a href="'+esc(url)+'">'+esc(label)+'</a>'
    key=r['forum_id']
    ident='paper-'+key
    parts=[]
    for kind,title,body,span in blocks(r):
        loc=' · '.join(a(*v) for v in refs(r,span))
        element='blockquote' if kind=='quote' else 'div'
        parts.append(f'<{element} class="{kind}"><h5>{title} <small>{loc}</small></h5>'+
                     ''.join(f'<p>{esc(par)}</p>' for par in body.split('\n\n'))+f'</{element}>')
    source=''.join(a(*v) for v in links(r))
    local=''
    if r.get('local'):
        local=f'<a class="offline" href="../data/quant_conferences/{r["local"]}">Local PDF</a><a class="offline" href="../data/quant_conferences/index.html#p{key[1:]}">Library entry</a>'
    n=(' #'+key[1:]) if re.fullmatch(r'Q\d{3}',key) else ''
    return f'''<article id="{ident}" data-venue="{r['venue']}" data-number="{esc(n.strip())}">
<div class="folio"><a href="#{ident}">{r['section']} &nbsp;·&nbsp; {esc(r['short'])}</a><span>{r['venue']} {r['year']}{n}</span></div>
<h4>{esc(r['title'])}</h4><div class="author">{esc(byline(r))}</div>
{''.join(parts)}
<footer>{source}{local}<a class="offline" href="#{r['chapter']}">Chapter index ↑</a></footer></article>'''

def organize(items):
    sub=defaultdict(list)
    chapters={}
    for v,(_,title,folder) in VOLUMES.items():
        if v=='a':
            (D/'appendix').mkdir(exist_ok=True)
            for c,name in json.loads((D/'appendix.json').read_text('utf8')).items():
                chapters[c]=(name,D/'appendix'/f'{int(c[1:]):02d}.md')
        else:
            for path in sorted((BOOK/folder).glob('[0-9][0-9]-*.md')):
                c=v+str(int(path.name[:2]))
                chapters[c]=(path.read_text('utf8').splitlines()[0][2:],path)
    assert len(chapters)==33
    remaining=set(items)
    with (D/'placement.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            k=row['id']
            remaining.remove(k)
            x=items[k]
            c=row['chapter']
            assert c in chapters and x['main']==(c[0]!='a'),k
            x.update(chapter=c,short=row['short_name'])
            sub[c].append(x)
    assert not remaining and set(sub)==set(chapters)
    for c,rows in sub.items():
        rows.sort(key=lambda x:(x['forum_id']!='Q000',x['year'],x['short'].casefold(),x['forum_id']))
        for n,x in enumerate(rows,1):x['section']=f'{VOLUMES[c[0]][0]}.{c[1:]}.{n}'
    return chapters,sub

def write_chapter(c,title,path,rows):
    links=' · '.join(f'[{x["short"]}](../../../output/main-conference.html#paper-{x["forum_id"]})' for x in rows)
    block='\n\n'.join(md(x) for x in rows)
    if c[0]=='a':
        path.write_text(f'# {title}\n\n[All chapters](../README.md)\n\n### Manuscript studies\n\n'+links.replace('../../../output','../../../../output')+'\n\n'+block+'\n','utf8')
        return
    original=path.read_text('utf8')
    clean=re.sub(re.escape(MARKER)+r'.*?'+re.escape(END)+r'\n\n','',original,flags=re.S)
    assert MARKER not in clean and END not in clean
    place='\n## Negative results\n' if '\n## Negative results\n' in clean else '\n## Future work\n'
    assert clean.count(place)==1
    new=MARKER+'\n## Conference papers\n\n'+f'[Read this chapter in the paper edition](../../../output/main-conference.html#{c})\n\n'
    new+=links+'\n\n### Manuscript studies\n\n'+block+'\n\n'+END+'\n\n'
    path.write_text(clean.replace(place,'\n'+new+place[1:]),'utf8')

def build():
    items=sources()
    chapters,sub=organize(items)
    toc=[]; sections=[]; index=[]; mdlist=[]; ordered=[]
    for v,(roman,tit,folder) in VOLUMES.items():
        count=sum(len(rows) for c,rows in sub.items() if c[0]==v)
        if not count:continue
        part='Appendix' if v=='a' else 'Book '+roman
        toc.append(f'<h2>{part} <small>{count}</small></h2>')
        sections.append(f'<section class="book" id="book-{v}"><h2>{esc(tit)}</h2>')
        mdlist.append(f'## {part} · {tit}')
        for c,(title,path) in chapters.items():
            if c[0]!=v or not sub[c]:continue
            rows=sub[c]
            for n,x in enumerate(rows,len(ordered)+2):x['print_page']=n
            ordered.extend(rows)
            write_chapter(c,title,path,rows)
            chapter=f'{roman}.{c[1:]}'
            mdlist.append(f'### [{chapter} · {title}]({path.relative_to(D).as_posix() if v=="a" else "../"+str(path.relative_to(BOOK).as_posix())+"#conference-papers"})')
            mdlist.append(' · '.join(f'[{x["short"]}](../../../output/main-conference.html#paper-{x["forum_id"]})' for x in rows))
            toc.append(f'<a href="#{c}"><b>{c[1:]}</b><span>{esc(title)}</span><small>{len(rows)}</small></a>')
            idx=''.join(f'<a href="#paper-{x["forum_id"]}">{esc(x["short"])}</a>' for x in rows)
            sections.append(f'<section class="chapter" id="{c}"><div class="chapterhead"><div class="eyebrow">{part} &nbsp; / &nbsp; Chapter {c[1:]}</div><h3>{esc(title)}</h3><nav>{idx}</nav></div>')
            for x in rows:
                sections.append(html(x))
                index.append(dict(chapter=c,section=x['section'],id=x['forum_id'],venue=x['venue'],year=x['year'],short=x['short'],title=x['title'],
                                  body=' '.join([byline(x)]+[b[2] for b in blocks(x)]),content=html(x)))
            sections.append('</section>')
        sections.append('</section>')
    template=(D/'reader.html.in').read_text('utf8')
    page=template.replace('@CONTENTS@','\n'.join(toc)).replace('@TEXT@','\n'.join(sections))
    for name in ('main-conference.html','accepted-papers.html'):
        (SITE/name).write_text(page,'utf8')
    (D/'README.md').write_text((D/'intro.md').read_text('utf8').rstrip()+'\n\n'+'\n\n'.join(mdlist)+'\n','utf8')
    (D/'book-entries.json').write_text(json.dumps([x for x in index if not x['chapter'].startswith('a')],ensure_ascii=False),'utf8')
    fields=['section','print_page','forum_id','venue','year','title','short','authors','method_pages','experiment_pages','result_pages','additional_pages','words','paper_url','source']
    with (D/'coverage.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fields,extrasaction='ignore')
        w.writeheader()
        w.writerows(ordered)
    print('Sections',len(items),Counter(r['venue'] for r in ordered))
    for main in [True,False]:
        lens=[x['words'] for x in ordered if x['main']==main]
        if not lens:continue
        print('Books' if main else 'Appendix',len(lens),'words',sum(lens),'min / median / max',min(lens),median(lens),max(lens))
if __name__=='__main__':build()
