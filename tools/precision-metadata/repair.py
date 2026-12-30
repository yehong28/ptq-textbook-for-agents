import argparse,collections,gzip,hashlib,json,pathlib,re
from functools import lru_cache
PARSER_VERSION='1.3'
FIELDS=('weight_bits','activation_bits','kv_bits')
VAL=r'[1-9][0-9]?(?:\.[0-9]+)?'
BASELINE=re.compile(r'(?i)^(?:(?:full\s+)?(?:BF16|FP16|FP32|FP|full.precision)(?:\s+(?:baseline|reference|model))?|(?:baseline|reference|original|unquantized)(?:\s+(?:BF16|FP16|FP32|FP|full.precision))?)$')
WA=re.compile(rf'(?i)(?<![a-z0-9])W\s*({VAL})\s*[-_/ ]?A\s*({VAL})(?:\s*[-_/ ]?KV\s*({VAL}))?(?!\d|\.)')
KV=re.compile(rf'(?i)(?<![a-z0-9])KV\s*[:=]?\s*({VAL})(?![a-z0-9.])')
KVP=re.compile(rf'(?i)(?<![a-z0-9])K\s*({VAL})\s*[/ ]?V\s*({VAL})(?![a-z0-9.])')
SCOPE=re.compile(r'(?i)\b(experts?|router|attention|draft|verifier|verification|vision|visual|acoustic|head|layer|matrix|linear.only|embedding|channel|token|block|LoRA)\b')
MULTI=re.compile(r'(?i)\b(?:train(?:ed|ing)?|calibrat(?:ed|ion)|target|draft|verifier|verification|relative to|vs\.?|reference in|baseline in|except|pretrain(?:ed|ing)?|LoRA)\b|→|->|\+')

def explicit_scope(s):
    m=SCOPE.search(s)
    if not m:return 'unspecified'
    if 'expert' in m[0].lower():return 'experts'
    return 'layer/component'

def evidence(field,val,scope='unspecified',kind='transcribed_header'):
    return {'kind':kind,'field':field,'text':val,'scope':scope}

def status(v):
    if re.fullmatch(VAL,str(v)):return 'reported_exact' if str(v).replace('.','',1).isdigit() and float(v).is_integer() else 'reported_effective'
    if str(v).lower()=='full precision':return 'unquantized_unspecified'
    return 'reported_mixed' if re.search(r'(?i)MP|mixed|/|[{}]|[+-]|K\d+V\d+',str(v)) else 'reported_qualified'

def source_rules(r):
    p,m,l=r['paper_id'],r['method'] or '',r['locator']
    a=[]
    def setv(f,v,scope,ref,st='reported_exact'):
        a.append((f,v,scope,{'kind':'source_prose','source':ref,'scope':scope},st))
    if p=='Q107' and l=='Table 1':
        setv('kv_bits',None,'model','Table 1: molecule graph diffusion evaluation; no autoregressive KV cache in this evaluation','not_applicable')
    if p=='6PlfDcC0PM' and l in ('Table 1','Table 2') and m in ('JSQ','SGPTQ','OBR','Ours'):
        for f in FIELDS[:2]:setv(f,'4','experts','Table 1 caption specifies W4A4 expert representation; same paired 4:8 format in Table 2.')
    if p=='1mmsBjYOlx' and l in ('Table 1','Table 2','Table 3'):
        if 'BF16' in m and 'FullKV' in m:
            setv('kv_bits','16','model','Sections 5 and 5.1: BF16 reference 16 bits per KV element','unquantized_exact')
        # Historical payload bits are effective; not nominal cache bit-width. Leave numeric KV column null.
        if re.search(r'(?:8|16)×',m):
            b='1' if '16×' in m else '2'
            setv('kv_bits',b,'historical_KV_payload',f'Sections 5 and 5.1: {b} equivalent bits per historical KV element, excluding exact recent BF16 buffer','reported_effective')
    if p=='FThYK1pTZc' and l in ('Table 2','Table 4'):
        if m=='FullKV':setv('kv_bits','16','model','Experimental setup, KV compression baselines: FullKV uncompressed fp16 cache','unquantized_exact')
        if m in ('SnapKV','PyramidKV','H2O','H2O ‡','StreamingLLM'):
            setv('kv_bits','16','retained_tokens','Experimental setup, matching two families: token dropping retains subset in fp16','unquantized_exact')
    fmt=r['format'] or ''
    if p=='Q220' and l in ('Table 1','Table 2','Table 3') and fmt in ('MXFP4','BINT4'):
        for f in FIELDS[:2]:setv(f,'4','model','Section 2: evaluation explicitly restricted to fully quantized W4A4 PTQ, no mixed precision.')
    if p=='Q176' and l=='Table 1' and fmt in ('MXFP4','MXINT4'):
        for f in FIELDS[:2]:setv(f,'4','model','Table 1 common setup; Appendix performance tables describe MXFP4 and MXINT4 weight and activation quantization.')
    if p=='Q387' and l in ('Table 1','Table 2','Table 3') and re.fullmatch(r'INT[2348]',fmt):
        setv('weight_bits',fmt[3:],'model','Tables 1–3 precision; discussion explicitly identifies weight-only quantization.')
        setv('activation_bits',None,'model','Discussion explicitly identifies weight-only quantization. Activation dtype not established.','unquantized_unspecified')
    if p=='Q116' and l in ('Table 3','Table 6'):
        if re.fullmatch(r'INT[2348]',fmt):setv('activation_bits',None,'model','Tables 3 and 6 captions explicitly state weight-only quantization.','unquantized_unspecified')
    if p=='chapter:2606.25519' and l in ('Table 1','Table 2','Table 3','Table 4') and fmt in ('INT3','INT4'):
        setv('activation_bits',None,'model','Experimental setup explicitly restricted to weight-only PTQ; deployment dtype not established here.','unquantized_unspecified')
    if p=='ypARYhkNKF' and l in ('Table 1','Table 2','Table 3','Table 4','Table 5') and fmt=='NVFP4':
        setv('activation_bits',None,'model','Baselines subsection explicitly states NVFP4 weight-only PTQ; Appendix Table 13 W4A4 is distinct from these main tables.','unquantized_unspecified')
    if p=='chapter:2608.01847' and l in ('Table 1','Table 2','Table 3') and fmt in ('NVFP4','MXFP4'):
        for f in FIELDS[:2]:setv(f,'4','model','Implementation Details: both weights and activations of all linear layers are FP4; Tables 1–3 format comparisons.')
    if p=='WvFoJccpo8' and l in ('Table 1','Table 3','Table 4') and fmt in ('2','3','4') and m in ('QLoRA w/ GPTQ','QA-LoRA'):
        setv('weight_bits',fmt,'model','Figure 1 caption and Table 1/3/4 bit columns; QA-LoRA and post-merged GPTQ applied to deployed weights.')
        setv('activation_bits',None,'model','QA-LoRA weight quantization setting; activation width not established.','unquantized_unspecified')
    if p in ('Q201','Q378') and l=='Table 3':
        setv('kv_bits',None,'model','Table 3 image super-resolution evaluation, not autoregressive decoding.','not_applicable')
        if m=='Bicubic':
            for f in FIELDS[:2]:setv(f,None,'model','Bicubic interpolation has no learned model weights or neural activations.','not_applicable')
        elif re.fullmatch(r'[234]\s*bits?',fmt):
            v=fmt.split()[0];st='reported_exact';
            for f in FIELDS[:2]:setv(f,v,'model','Method section quantizes weights and activations; Table 3 Bit column reports matched precision.')
    if p=='Q086' and l in ('Table 2','Table 3'):
        setv('kv_bits',None,'model','Tiny object detection with ResNet-18, not autoregressive decoder inference.','not_applicable')
        if fmt in ('1-1','4-4','32-32'):
            for f,v in zip(FIELDS[:2],fmt.split('-')):setv(f,v,'layer/component','Table 2/3 #Bits column paired nominal weight and activation precision; implementation excludes first, shortcut and last layers from binarization.')
    return a

def repair(r):
    meta={}; candidates=collections.defaultdict(list); flags=[]
    def add(f,v,scope,ev,st='reported_exact'):
        candidates[f].append((v,scope,ev,st))
    for field in ('format','method','protocol'):
        s=r[field] or ''
        if not s or MULTI.search(s):continue
        # Panel is authoritative only if it is the sole header designation.
        if field=='protocol' and BASELINE.fullmatch(r['method'] or ''):continue
        if field=='protocol' and not re.fullmatch(r'(?i)(?:[A-Z0-9-]+ )?W\d+(?:A\d+)?(?:KV\d+)? panel',s):continue
        if len(s)>95:continue
        scope=explicit_scope(s)
        # Grouped W-E-A / E-W-A precision columns map in the stated order.
        triple=re.fullmatch(r'(?i)([WEA])[-/]([WEA])[-/]([WEA])\s+('+VAL+r')[-/]('+VAL+r')[-/]('+VAL+r')',s)
        if triple and len(set(x.upper() for x in triple.groups()[:3]))==3:
            for tag,v in zip(triple.groups()[:3],triple.groups()[3:]):
                f={'W':'weight_bits','A':'activation_bits'}.get(tag.upper())
                if f:add(f,v,scope,evidence(field,s,scope))
            continue
        for m in WA.finditer(s):
            for f,v in zip(FIELDS,m.groups()):
                if v:add(f,v,scope,evidence(field,s,scope))
        # Bare W/A precision tokens: explicit type prefix and no numeric unit ambiguity.
        if not WA.search(s):
            for f,tag in [('weight_bits','W'),('activation_bits','A')]:
                for m in re.finditer(rf'(?i)(?<![a-z0-9]){tag}\s*({VAL})(?![a-z0-9.])',s):
                    add(f,m[1],scope,evidence(field,s,scope))
        for m in KV.finditer(s):add('kv_bits',m[1],scope,evidence(field,s,scope))
        for m in KVP.finditer(s):add('kv_bits',m[1] if m[1]==m[2] else m[1]+'/'+m[2],'key/value',evidence(field,s,'key/value'), 'reported_exact' if m[1]==m[2] else 'reported_mixed')
        if field=='format':
            for tag,f in [(r'weights?', 'weight_bits'),(r'activations?', 'activation_bits'),(r'KV(?: cache)?','kv_bits')]:
                for m in re.finditer(rf'(?i)(?<![a-z0-9])(?:INT|FP|BF|NF)?({VAL})\s*[- ]?(?:bit[s]?)?\s+{tag}\b',s):add(f,m[1],scope,evidence(field,s,scope))
    # Only baseline labels make model-wide FP width sufficiently definite.
    m=r['method'] or ''; fmt=r['format'] or ''
    if BASELINE.fullmatch(m) and not r['mixed_precision']:
        vals=set(re.findall(r'(?i)\b(?:BF|FP)(16|32)\b',m+' '+fmt))
        if len(vals)==1 and (not fmt or re.fullmatch(r'(?i)(?:BF|FP)(16|32)',fmt)):
            v=next(iter(vals))
            for f in FIELDS[:2]:add(f,v,'model',evidence('method/format',m+' / '+fmt,'model'),'unquantized_exact')
        elif re.fullmatch(r'(?i)(?:FP|full.precision|unquantized)',m) and not fmt:
            for f in FIELDS[:2]:add(f,None,'model',evidence('method',m,'model'),'unquantized_unspecified')
    # Format may explicitly identify only weight quantization; activation width remains unspecified.
    if re.search(r'(?i)\bweight.only\b',fmt) and not r['activation_bits']:
        add('activation_bits',None,'unspecified',evidence('format',fmt),'unquantized_unspecified')
    for f,v,scope,ev,st in source_rules(r):add(f,v,scope,ev,st)
    for f in FIELDS:
        original=r[f]; c=candidates[f]
        if original is not None:
            # Existing row value is authoritative, but flag a conflicting exact width in scoped labels.
            cs={v for v,scope,ev,st in c if v is not None and scope not in ('experts','layer/component','historical_KV_payload','retained_tokens')}
            if re.fullmatch(VAL,str(original)) and float(original).is_integer() and cs and str(original) not in cs:
                flags.append({'field':f,'reason':'original_vs_transcribed_explicit_label','original':original,'candidates':sorted(cs)})
            scope=explicit_scope(r['format'] or '')
            meta[f]={'status':status(original),'scope':scope,'evidence':[evidence(f,original,scope,'original_transcription')]}
            continue
        if not c:
            meta[f]={'status':'unresolved','scope':'unspecified','evidence':[]};continue
        # Source-reviewed rules take precedence over generalized header scope.
        src=[t for t in c if t[2]['kind']=='source_prose']; c=src or c
        vs={v for v,s,e,st in c if v is not None}
        if len(vs)>1:
            meta[f]={'status':'conflict','scope':'unspecified','evidence':[x[2] for x in c]};flags.append({'field':f,'reason':'candidate_disagreement','candidates':sorted(vs)});continue
        v=next(iter(vs)) if vs else None
        x=next(t for t in c if t[0]==v)
        sc=x[1]; st=x[3]
        # No scoped width is silently presented as a whole-model width; store scoped precision only in metadata.
        if v and sc not in ('experts','layer/component','historical_KV_payload','retained_tokens'):
            r[f]=v
        meta[f]={'status':st,'scope':sc,'value':v,'evidence':[x[2] for x in c]}
    if flags:meta['qa_flags']=flags
    return meta

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=pathlib.Path,required=True);p.add_argument('--out',type=pathlib.Path,required=True);a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    before=collections.Counter();after=collections.Counter();statuses=collections.Counter();rec=collections.Counter();papers=set(); changed_papers=set();flags=collections.Counter();n=0;sha=hashlib.sha256()
    with gzip.open(a.input,'rt',encoding='utf8') as src,gzip.open(a.out/'precision_overlay.jsonl.gz','wt',encoding='utf8',compresslevel=4) as fout, gzip.open(a.out/'combined.repaired.jsonl.gz','wt',encoding='utf8',compresslevel=4) as full:
        for line in src:
            sha.update(line.encode());raw=json.loads(line);r=raw.copy();n+=1;papers.add(r['paper_id']);meta=repair(r)
            changes={f:r[f] for f in FIELDS if raw[f]!=r[f]}
            for f in FIELDS:
                before[f]+=raw[f] is None;after[f]+=r[f] is None; statuses[(f,meta[f]['status'])]+=1
                if f in changes:rec[(f,r['paper_id'])]+=1;changed_papers.add(r['paper_id'])
            for x in meta.get('qa_flags',[]):flags[x['field']]+=1
            # All preexisting fields other than safely recovered precision remain exactly unchanged.
            assert all(raw[k]==r[k] for k in raw if k not in changes)
            r['precision_metadata']=meta
            fout.write(json.dumps({'id':r['id'],'updates':changes,'precision_metadata':meta},ensure_ascii=False,separators=(',',':'))+'\n')
            full.write(json.dumps(r,ensure_ascii=False,separators=(',',':'))+'\n')
    manifest={'version':PARSER_VERSION,'input_sha256_decompressed':sha.hexdigest(),'cells':n,'papers':len(papers),'papers_with_width_updates':len(changed_papers),'missing_before':dict(before),'missing_after':dict(after),'recovered':{f:before[f]-after[f] for f in FIELDS},'status_counts':{f:{st:v for (ff,st),v in statuses.items() if ff==f} for f in FIELDS},'flag_counts':dict(flags),'top_papers':[{ 'field':f,'paper':p,'new_cells':v} for (f,p),v in rec.most_common(100)]}
    (a.out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8');print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()



