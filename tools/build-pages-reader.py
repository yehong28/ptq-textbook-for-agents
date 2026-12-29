"""Build the public research database only; do not publish the textbook."""
import argparse,json,re,subprocess,shutil
from pathlib import Path
ROOT=Path(__file__).resolve().parent.parent
HIDDEN_FIELDS={'library_id','pdf_file','notes_file','code_walkthrough','Index passage'}
PRIVATE_TEXT=re.compile(r'C:\\Users\\|/home/yehong(?:/|\b)|daos_mount|borealis-uan|gitlab\.intel\.com|intel\.sharepoint\.com|gh[pousr]_[A-Za-z0-9]{30,}|sk-(?:proj-)?[A-Za-z0-9_-]{24,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----',re.I)
DATA=re.compile(r'(<script id="paper-data" type="application/json">)(.*?)(</script>)',re.S)
KINDS={'Method walkthrough','Repository reading','Method analysis'}
BOOK_PATH=re.compile(r'(?:^|[./])(?:ptq/textbook|output|reviews/readings|core|details)/',re.I)
FENCE=re.compile(r'(?ms)^\s*```[^\n]*\n.*?^\s*```[^\n]*$')
QUOTE=re.compile(r'(?m)^(?:\s*>[^\n]*\n?)+')
MDLINK=re.compile(r'\[([^\]]+)\]\(([^)]+)\)')

def clean_body(s):
    # Preserve original algorithm descriptions and evidence links, not verbatim blocks.
    s=FENCE.sub('\n[Verbatim code block omitted; consult the pinned source citation.]\n',s)
    s=QUOTE.sub('[Quoted passage omitted; consult the original source.]\n',s)
    return MDLINK.sub(lambda m:m[0] if m[2].startswith(('https://','http://','#')) and not BOOK_PATH.search(m[2]) else m[1],s)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True);a=p.parse_args();out=a.out.resolve()
    if out==ROOT or out in ROOT.parents or (out.exists() and any(out.iterdir())):raise SystemExit('Choose a new empty output directory')
    out.mkdir(parents=True,exist_ok=True)
    revision=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip()
    src=(ROOT/'paper-index.html').read_text('utf8');m=DATA.search(src);d=json.loads(m[2]);removed=0;kept=0;contributions=0;abstract_count=0
    abstract_file=ROOT/'tools/public-abstracts.jsonl'
    abstracts={r['paper_id']:r for r in map(json.loads,abstract_file.read_text('utf8').splitlines())} if abstract_file.exists() else {}
    d['fields']['Abstract metadata']=['Forum URL','Snapshot source','Snapshot year','Snapshot revision','OpenReview note revision','Rights','Rights URL']
    d['fields'].pop('Chapter',None);d['chapters']={}
    for cols in d['fields'].values():cols[:]=[c for c in cols if c not in HIDDEN_FIELDS]
    for paper in d['papers']:
        paper['reading']='';paper['tables'].pop('Chapter',None)
        for rows in paper['tables'].values():
            for row in rows:
                for k in HIDDEN_FIELDS:removed+=bool(row.pop(k,None))
                for k,v in list(row.items()):
                    if isinstance(v,str) and BOOK_PATH.search(v):row[k]=''
        notes=[]; contribution=None
        abstract=abstracts.get(paper['id'])
        if abstract:
            # Exact forum join was checked by the offline source validation step.
            if paper['url']!=abstract['source_url'] and paper['id'] not in paper['url']:raise SystemExit('Abstract record identity mismatch')
            paper['tables']['Abstract metadata']=[{'Forum URL':abstract['source_url'],'Snapshot source':abstract['metadata_source_url'],'Snapshot year':str(abstract['snapshot_year']),'Snapshot revision':abstract['snapshot_revision'],'OpenReview note revision':'Not established','Rights':abstract['rights'],'Rights URL':abstract['rights_url']}]
            notes.append({'kind':'Author abstract (metadata)','body':abstract['abstract'],'preview':abstract['abstract'][:360],'chapters':[],'source':abstract['source_url'],'metadataSource':abstract['metadata_source_url'],'snapshotRevision':abstract['snapshot_revision'],'snapshotYear':str(abstract['snapshot_year']),'rightsURL':abstract['rights_url']})
            abstract_count+=1
        for source_note in paper['writeups']:
            if source_note['kind']!='Conference paper reading':continue
            section=re.search(r'(?ims)^#{4,6}\s+What the paper does[^\n]*\n+(.*?)(?=^#{4,6}\s|\Z)',source_note['body'])
            if section:
                paras=[x.strip() for x in section[1].split('\n\n') if x.strip()]
                contribution=clean_body('\n\n'.join(paras[:2]))
                break
        if not contribution:
            contribution=next((r.get('contribution') for r in paper['tables'].get('ICLR metadata',[]) if r.get('contribution')),None)
        if contribution:
            notes.append({'kind':'Contribution synopsis','body':contribution+'\n\nPaper contribution restated in catalog notes, not the original abstract. See the linked primary source.','preview':contribution[:360],'chapters':[],'source':paper['url']})
            contributions+=1
        for n in paper['writeups']:
            if n['kind'] not in KINDS:continue
            n['chapters']=[];n['body']=clean_body(n['body']);n['preview']=clean_body(n.get('preview',''))
            n.pop('bodySource',None);source=n.get('source','')
            if not source.startswith(('https://','http://')):
                if not source.startswith('ptq/repository-walkthroughs/'):n['source']=paper['url']
                else:n['source']='https://github.com/yehong28/ptq-textbook-for-agents/blob/'+revision+'/'+source
            notes.append(n)
        paper['writeups']=notes;kept+=len(notes)
    payload=json.dumps(d,ensure_ascii=False,separators=(',',':')).replace('<','\\u003c');src=src[:m.start(2)]+payload+src[m.end(2):]
    src=src.replace('Quantization paper write-ups','Quantization research database')
    # Abstract is authored metadata, rendered literally (not Markdown/AI prose).
    source_pattern='  const body=element("div"); body.className="written";'
    source_patch=source_pattern+'''
  if(note.kind==="Author abstract (metadata)"){
    const text=element("p",note.body);text.style.whiteSpace="pre-wrap";text.style.overflowWrap="anywhere";body.append(text);
    const provenance=element("p","Author abstract as archived in public OpenReview metadata. Paper Copilot "+note.snapshotYear+" snapshot "+note.snapshotRevision+"; exact OpenReview note revision not established. ");
    provenance.append(link("Pinned metadata source",note.metadataSource),element("span"," · "),link("OpenReview metadata rights (CC0 to extent owned)",note.rightsURL));body.append(provenance);return body;
  }'''
    if src.count(source_pattern)!=1:raise SystemExit('Unexpected reader function; review before publishing')
    src=src.replace(source_pattern,source_patch)
    src=src.replace('note.kind==="Repository reading" ? "Repository at this revision" :','note.kind==="Author abstract (metadata)" ? "Original OpenReview forum" : note.kind==="Repository reading" ? "Repository at this revision" :')
    src=src.replace('<label>Chapter<select id="chapter"><option value="">All chapters</option></select></label>','<label hidden>Topic<select id="chapter"><option value="">All topics</option></select></label>')
    src=re.sub(r'<label>Collection<select id="scope">.*?</select></label>','<label>Collection<select id="scope"><option value="all">All catalog records</option><option value="writeups">Papers with abstracts, contributions or walkthroughs</option></select></label>',src,flags=re.S)
    src=src.replace('<main><h1>','<main><p><a href="index.html">Research database home</a></p><h1>',1)
    src=src.replace('Core papers tagged Method','Core papers tagged Method').replace('All write-ups','All walkthroughs')
    if PRIVATE_TEXT.search(src):raise SystemExit('Private path, host or credential pattern in staged catalog')
    (out/'paper-index.html').write_text(src,encoding='utf8',newline='\n')
    benchmark=ROOT/'tools/build-benchmark-explorer.py'
    if benchmark.exists():subprocess.run(['python',str(benchmark),'--out',str(out/'benchmarks.html')],check=True)
    bl='<article><h2><a href="benchmarks.html">Benchmark explorer</a></h2><p>Browse reported scores by exact model, benchmark, precision and paper.</p></article>' if (out/'benchmarks.html').exists() else '<article><h2>Benchmark explorer</h2><p>Human-facing result browser is coming soon. The current <a href="https://github.com/yehong28/ptq-textbook-for-agents/tree/main/benchmarks">partial benchmark dataset</a> is available as machine-readable metadata.</p></article>'
    landing='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Quantization research database</title><style>body{font:17px/1.6 system-ui;background:#f8faf9;color:#213a35;margin:auto;max-width:780px;padding:36px 20px}h1{font:600 clamp(2rem,6vw,3.5rem)/1.1 Georgia,serif}a{color:#006452}article{padding:24px 0;border-top:1px solid #c7d2ce}h2{margin:0}p{margin:.7em 0}</style></head><body><h1>Quantization research database</h1><p>Paper-level metadata, implementation walkthroughs and reported experimental results.</p><article><h2><a href="paper-index.html">Paper catalog &amp; implementation walkthroughs</a></h2><p>2,849 catalog records; filter model, method, precision, venue, year and evidence. Browse '''+str(abstract_count)+''' author abstracts from public OpenReview metadata, contribution synopses, searchable walkthroughs and pinned primary-source links. Abstracts from other sources and figures are not copied.</p></article>'''+bl+'''<p>Research index only; textbook editions, labs and raw research files are not hosted here.</p></body></html>'''
    (out/'index.html').write_text(landing,encoding='utf8');(out/'.nojekyll').write_text('',encoding='utf8')
    (out/'LICENSE-katex').write_text((ROOT/'vendor/katex-0.16.25/LICENSE').read_text('utf8'),encoding='utf8')
    print(json.dumps({'revision':revision,'papers':len(d['papers']),'catalog_note_records':kept,'contribution_synopses':contributions,'author_abstract_metadata':abstract_count,'private_metadata_removed':removed,'files':sorted(f.name for f in out.iterdir())},indent=2))
if __name__=='__main__':main()