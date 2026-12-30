"""Conservative label-based base-provider navigation; not a checkpoint identity join.
Every recognized family has a publisher/official release source. Never uses paper year.
An unrecognized label is retained, with provider/release/checkpoint unknown.
"""
import re,collections
META={
 '1':(2023,'https://ai.meta.com/blog/large-language-model-llama-meta-ai/'),
 '2':(2023,'https://ai.meta.com/blog/llama-2/'),
 '3':(2024,'https://ai.meta.com/blog/meta-Llama-3/'),
 '3.1':(2024,'https://ai.meta.com/blog/meta-llama-3-1/'),
 '3.2':(2024,'https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/'),
 '3.3':(2024,'https://huggingface.co/meta-llama/Llama-3.3-70B-Instruct'),
 '4':(2025,'https://ai.meta.com/blog/llama-4-multimodal-intelligence/'),
}
QWEN={
 '1.5':(2024,'https://qwenlm.github.io/blog/qwen1.5/'),
 '2':(2024,'https://qwenlm.github.io/blog/qwen2/'),
 '2.5':(2024,'https://qwenlm.github.io/blog/qwen2.5/'),
 '3':(2025,'https://github.com/QwenLM/Qwen3'),
 '3.5':(2026,'https://github.com/QwenLM/Qwen3.8'),
 '3.6':(2026,'https://github.com/QwenLM/Qwen3.8'),
 '3.8':(2026,'https://github.com/QwenLM/Qwen3.8'),
 '4':(2026,'https://github.com/QwenLM/Qwen4'),
}
DISTILL='https://github.com/deepseek-ai/DeepSeek-R1/blob/main/README.md'
OTHER=[
 (r'^opt(?:-|\d)', 'Meta','OPT',2022,'https://ai.meta.com/blog/democratizing-access-to-large-scale-language-models-with-opt-175b/'),
 (r'^roberta(?:-|base|large|$)', 'Meta','RoBERTa',None,'https://github.com/facebookresearch/fairseq/tree/main/examples/roberta'),
 (r'^bart(?:-|base|large|$)', 'Meta','BART',None,'https://github.com/facebookresearch/fairseq/tree/main/examples/bart'),
 (r'^bert(?:-|base|large|$)', 'Google','BERT',None,'https://github.com/google-research/bert'),
 (r'^(?:flan-?)?t5(?:-|small|base|large|$)', 'Google','T5',None,'https://github.com/google-research/text-to-text-transfer-transformer'),
 (r'^gpt-?2(?:-|small|medium|large|xl|$)', 'OpenAI','GPT-2',2019,'https://github.com/openai/gpt-2'),
 (r'^pythia(?:-|\d)', 'EleutherAI','Pythia',2023,'https://github.com/EleutherAI/pythia'),
 (r'^olmoe(?:-|\d|$)', 'AI2','OLMoE',None,'https://github.com/allenai/OLMoE'),
 (r'^olmo(?:-|\d|$)', 'AI2','OLMo',None,'https://github.com/allenai/OLMo'),
]

def info(provider=None,family=None,year=None,base=None,source=None,uploader=None,relationship='Label-based family mapping; exact revision not established'):
    return {'provider':provider,'family':family,'year':year,'base_checkpoint':base,'source':source,'uploader':uploader,'relationship':relationship}

def classify(label):
    if not label:return info(relationship='Model label not reported')
    raw=label.strip(); uploader=None; text=raw
    # Namespace is only an explicitly printed uploader label, not the base provider.
    if re.fullmatch(r'[^/\s]+/[^/]+',raw):uploader,text=raw.split('/',1)
    t=re.sub(r'[ _]+','-',text.lower()).replace('×','x');t=re.sub(r'-+','-',t)
    t=re.sub(r'^qwen-(?=\d)','qwen',t)
    comp=t.replace('-','')
    # Official distillation lineage is explicit, separate from uploader or quantizer.
    m=re.fullmatch(r'deepseekr1distill(qwen|llama)(1\.5|7|8|14|32|70)b(?:awq|gptq|gguf)?',comp)
    if m:
        brand,size=m.groups()
        if brand=='qwen' and size in ['1.5','7','14','32']:
            base='Qwen2.5-'+('Math-' if size in ('1.5','7') else '')+size+'B'
            return info('Alibaba / Qwen','Qwen Math' if 'Math' in base else 'Qwen',2024,base,DISTILL,uploader or 'DeepSeek (documented distiller)','Official DeepSeek-R1 distill lineage; base release, not distill release')
        if brand=='llama' and size in ['8','70']:
            base='Llama-3.1-8B' if size=='8' else 'Llama-3.3-70B-Instruct'
            return info('Meta','Llama',2024,base,DISTILL,uploader or 'DeepSeek (documented distiller)','Official DeepSeek-R1 distill lineage; base release, not distill release')
    # Ambiguous R1-Qwen labels remain Qwen family only, no asserted checkpoint or year.
    if re.match(r'(?:deepseekr1distill|r1)qwen',comp):return info('Alibaba / Qwen','Qwen',None,None,DISTILL,uploader,'Qwen lineage indicated by label; exact original checkpoint unclear')
    if re.match(r'(?:deepseekr1distill|r1)llama',comp):return info('Meta','Llama',None,None,DISTILL,uploader,'Llama lineage indicated by label; exact original checkpoint unclear')
    # Llama versions: use explicit version and documented size, do not turn "Llama" into a guessed release.
    l=re.match(r'(?:meta-?)?llama(?:-?(3\.1|3\.2|3\.3|[1234])-)?-?(scout|maverick|\d+(?:\.\d+)?[bm])(?=$|-)',t)
    if l:
        version,size=l.groups();size=size.upper()
        if version is None and size in ['7B','13B','30B','33B','65B']:version='1'
        v=META.get(version)
        allowed={'1':{'7B','13B','30B','33B','65B'},'2':{'7B','13B','70B'},'3':{'8B','70B'},'3.1':{'8B','70B','405B'},'3.2':{'1B','3B','11B','90B'},'3.3':{'70B'},'4':{'SCOUT','MAVERICK'}}
        if v and size in allowed.get(version,set()):
            rest=t[l.end():]; tune='-Instruct' if re.search(r'(^|-)instruct(?:-|$)',rest) else '-Chat' if re.search(r'(^|-)chat(?:-|$)',rest) else '-Base' if re.search(r'(^|-)base(?:-|$)',rest) else ''
            return info('Meta','Llama',v[0],f'Llama-{version}-{size}'+tune,v[1],uploader)
        return info('Meta','Llama',None,None,META['2'][1],uploader)
    if re.match(r'(?:meta)?llama(?:[-\d]|$)',t): return info('Meta','Llama',None,None,META['2'][1],uploader)
    # Explicit Qwen1.5-MoE model card family; abbreviated MoE-only label stays raw.
    if re.fullmatch(r'qwen1\.5-moe-a2\.7b(?:-chat)?',t):
        return info('Alibaba / Qwen','Qwen MOE',2024,'Qwen1.5-MoE-A2.7B'+('-Chat' if t.endswith('-chat') else ''),'https://qwenlm.github.io/blog/qwen-moe/',uploader)
    # Alibaba/Qwen families and official subseries; dates below describe base release only.
    q=re.match(r'qwen(1\.5|2\.5|3\.5|3\.6|3\.8|[234])?(?:-?(vl|coder|math|omni|moe|next))?(?:-)?(\d+(?:\.\d+)?b(?:-?a\d+(?:\.\d+)?b)?)?',t)
    if q and (q.group(0)=='qwen' or len(q.group(0))>4):
        version,sub,size=q.groups();family='Qwen'+(' '+sub.upper() if sub in ['vl','moe'] else ' '+sub.title() if sub else '')
        v=QWEN.get(version)
        if sub=='vl' and version=='2.5':v=(2025,'https://qwenlm.github.io/blog/qwen2.5-vl/')
        elif sub=='vl' and version=='2':v=(2024,'https://qwenlm.github.io/blog/qwen2-vl/')
        elif sub=='vl' and version=='3':v=(2025,'https://github.com/QwenLM/Qwen3-VL')
        elif sub=='coder' and version=='3':v=(2025,'https://github.com/QwenLM/Qwen3-Coder')
        elif sub=='coder' and version=='2.5':v=(2024,'https://qwenlm.github.io/blog/qwen2.5-coder-family/')
        elif sub in ('math','omni','moe','next','vl','coder'):v=(None,v[1] if v else 'https://github.com/QwenLM/Qwen3')
        if v and size:
            rest=t[q.end():];tune='-Instruct' if re.search(r'(^|-)instruct(?:-|$)',rest) else '-Chat' if re.search(r'(^|-)chat(?:-|$)',rest) else '-Base' if re.search(r'(^|-)base(?:-|$)',rest) else '-Thinking' if re.search(r'(^|-)thinking(?:-|$)',rest) else ''
            date='-2507' if re.search(r'(^|-)2507(?:-|$)',rest) else ''
            return info('Alibaba / Qwen',family,v[0],f'Qwen{version}'+(f'-{sub.upper()}' if sub else '')+'-'+size.upper()+tune+date,v[1],uploader)
        return info('Alibaba / Qwen',family,None,None,(v or (None,'https://github.com/QwenLM/Qwen3'))[1],uploader)
    if re.match(r'qwen(?:-|\d|$)',t):return info('Alibaba / Qwen','Qwen',None,None,'https://github.com/QwenLM/Qwen3',uploader)
    # Mistral and Mixtral: only clearly established first releases and documented version names.
    if re.match(r'mixtral-?8x7b(?:-|$)',t):return info('Mistral AI','Mixtral',2023,'Mixtral-8x7B','https://mistral.ai/news/mixtral-of-experts/',uploader)
    if re.match(r'mixtral-?8x22b(?:-|$)',t):return info('Mistral AI','Mixtral',2024,'Mixtral-8x22B','https://mistral.ai/news/mixtral-8x22b/',uploader)
    if re.match(r'mistral-?7b(?:-|$)',t):
        m=re.search(r'v0\.(1|2|3)(?:-|$)',t)
        yr=2023 if m and m[1] in ('1','2') else 2024 if m and m[1]=='3' else None
        src={'1':'https://mistral.ai/news/announcing-mistral-7b/','2':'https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.2','3':'https://huggingface.co/mistralai/Mistral-7B-v0.3'}.get(m[1] if m else '1')
        return info('Mistral AI','Mistral',yr,'Mistral-7B'+('-Instruct' if 'instruct' in t else '')+(f'-v0.{m[1]}' if m else ' (version unknown)'),src,uploader)
    if re.match(r'(?:mistral|mixtral)(?:-|\d|$)',t):return info('Mistral AI','Mixtral' if t.startswith('mixtral') else 'Mistral',None,None,'https://mistral.ai/news/announcing-mistral-7b/',uploader)
    # Gemma family release years (Google). Ambiguous original labels retain unknown exact year.
    g=re.match(r'gemma(?:-)?(2|3|4)?-(\d+(?:\.\d+)?b)(?:-|$)',t)
    if g:
        ver,size=g.groups(); table={'2':(2024,'https://blog.google/innovation-and-ai/technology/developers-tools/google-gemma-2/'),'3':(2025,'https://blog.google/innovation-and-ai/technology/developers-tools/gemma-3/')}
        if ver is None and size in ['2b','7b']:v=(2024,'https://blog.google/innovation-and-ai/technology/developers-tools/gemma-open-models/')
        else:v=table.get(ver,(None,'https://blog.google/innovation-and-ai/technology/developers-tools/gemma-open-models/'))
        return info('Google','Gemma',v[0],('Gemma-'+(ver+'-' if ver else '')+size.upper()+('-it' if re.search(r'-it(?:-|$)',t) else '')),v[1],uploader)
    if re.match(r'gemma(?:-|\d|$)',t):return info('Google','Gemma',None,None,'https://blog.google/innovation-and-ai/technology/developers-tools/gemma-open-models/',uploader)
    # DeepSeek's own weights, excluding R1 distill labels handled above.
    if re.match(r'deepseek-?moe(?:-|\d|$)',t):return info('DeepSeek','DeepSeekMoE',2024,'DeepSeek-MoE-16B' if '16b' in t else None,'https://github.com/deepseek-ai/DeepSeek-MoE',uploader)
    if re.match(r'deepseek-?v2(?:-|$)',t):return info('DeepSeek','DeepSeek V2',2024,'DeepSeek-V2-Lite' if 'lite' in t else 'DeepSeek-V2','https://github.com/deepseek-ai/DeepSeek-V2',uploader)
    if re.match(r'deepseek-?v3(?:-|$)',t):return info('DeepSeek','DeepSeek V3',2024 if not re.search(r'(0324|v3-2|v3\.2)',t) else None,'DeepSeek-V3','https://github.com/deepseek-ai/DeepSeek-V3',uploader)
    if re.match(r'deepseek-?r1(?:-|$)',t):return info('DeepSeek','DeepSeek R1',2025,'DeepSeek-R1',DISTILL,uploader)
    if re.match(r'deepseek-?vl2(?:-|$)',t):return info('DeepSeek','DeepSeek-VL2',2024,None,'https://github.com/deepseek-ai/DeepSeek-VL2',uploader)
    if re.match(r'deepseek(?:-|\d|$)',t):return info('DeepSeek','DeepSeek (other)',None,None,'https://github.com/deepseek-ai',uploader)
    for pattern,provider,family,year,source in OTHER:
        if re.match(pattern,t):return info(provider,family,year,None,source,uploader)
    return info(uploader=uploader,relationship='Unmapped label; provider and release year left unknown')


def release_variant(label,m):
    """Navigation labels, not new factual checkpoint identities.
    Prefer recognized original checkpoint; if unknown, retain explicitly printed release
    only when it names one release, not a composite/different lineage or generic architecture.
    """
    raw=label or ''
    x=m['base_checkpoint'] or ''
    provider=m['provider']; family=m['family']
    # Avoid mapping multiple model labels to one original-model variant.
    if re.search(r'\s+(?:and|versus|vs\.?)\s+',raw,re.I) or re.search(r'\s*\+\s*(?:qwen|llama|deepseek|mistral|gemma)',raw,re.I) or re.search(r'(?i)[_-]like(?:$|[^A-Za-z])',raw):
        return None,None
    name=x or (raw.split('/',1)[-1] if raw else '')
    release=None; remainder=None
    if provider=='Alibaba / Qwen':
        hit=re.match(r'(?i)^qwen[ -]?(1\.5|2\.5|3\.5|3\.6|3\.8|[234])(?=$|[- _(/])',name)
        if hit:
            release='Qwen'+hit[1]
            remainder=name[hit.end():].strip('- _')
    elif provider=='Meta' and family=='Llama':
        hit=re.match(r'(?i)^(?:meta[-_ ]?)?llama[-_ ]?(3\.1|3\.2|3\.3|[1234])(?=$|[- _(/])',name)
        if hit:
            release='Llama '+hit[1]
            remainder=name[hit.end():].strip('- _')
    elif provider=='Google' and family=='Gemma':
        hit=re.match(r'(?i)^gemma[-_ ]?(2|3|4)(?=$|[- _(/])',name)
        if hit:
            release='Gemma '+hit[1]
            remainder=name[hit.end():].strip('- _')
        elif x and re.match(r'(?i)^gemma-\d+[bm]',x):
            release='Gemma (first release)';remainder=x[6:]
    elif provider=='DeepSeek':
        if family in ('DeepSeek V2','DeepSeek V3','DeepSeek R1','DeepSeekMoE','DeepSeek-VL2'):
            release=family
            remainder=re.sub(r'(?i)^deepseek[-_ ]?(?:v2|v3|r1|moe|vl2)[-_ ]?','',name)
    elif provider=='Mistral AI':
        if family=='Mixtral' and x:
            release='Mixtral';remainder=x.removeprefix('Mixtral-')
        elif family=='Mistral' and x:
            ver=re.search(r'v0\.[123]',x)
            release='Mistral '+ver[0] if ver else 'Mistral 7B (version unknown)'
            remainder=x.removeprefix('Mistral-')
    elif m['family']:
        # Family-level navigation only; no numeric release assertion.
        release=family+' (release unspecified)'
    if not release:
        return None,None
    if x and remainder:
        # Size, subseries and tuning variant are shown as recorded in the original checkpoint mapping.
        sub=re.match(r'(?i)^(VL|CODER|MATH|OMNI|MOE|NEXT)[- _]',remainder)
        if sub: remainder=remainder[sub.end():]
        sz=re.match(r'(?i)^(\d+(?:\.\d+)?[BMT](?:-?A\d+(?:\.\d+)?B)?|\d+x\d+B|SCOUT|MAVERICK)(?=$|[- _])',remainder)
        if sz:
            size=sz[0].upper();rest=remainder[sz.end():].strip('- _')
            # Keep the reported -IT token visible when normalization omitted it; it is an alias label, not a new identity.
            if not rest:
                if re.search(r'(?i)[-_]it(?:$|[-_ ])',raw):rest='IT (reported label)'
                elif re.search(r'(?i)[-_]inst\.(?:$|[-_ ])',raw):rest='Inst. (reported label)'
            parts=[size]
            if sub:parts.append(sub[0].strip('- _').upper())
            parts.append(rest if rest else 'tuning unspecified')
            return release,' · '.join(parts)
        return release,remainder
    # Missing original checkpoint: surface explicitly printed size/tuning as a label only.
    if remainder:
        hit=re.search(r'(?i)(?<![\d.])(\d+(?:\.\d+)?[BMT](?:[- ]?A\d+(?:\.\d+)?B)?)(?=$|[- _(),/])',remainder)
        if hit:
            subtype=re.search(r'(?i)(?:^|[- _])(base|instruct|chat|coder|vl|math|moe|thinking|next)(?=$|[- _])',remainder)
            return release,hit[1].upper()+(' · '+subtype[1] if subtype else '')+' · reported label (checkpoint unresolved)'
    return release,None


# First-party launch announcements. Dates are launch dates of the named release,
# not inferred checkpoint dates or repository upload timestamps.
GENERATION_DATES={
 'Llama 1':('2023-02-24','https://ai.meta.com/blog/large-language-model-llama-meta-ai/'),
 'Llama 2':('2023-07-18','https://ai.meta.com/blog/llama-2/'),
 'Llama 3':('2024-04-18','https://github.com/meta-llama/llama-models/blob/main/models/llama3/MODEL_CARD.md'),
 'Llama 3.1':('2024-07-23','https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md'),
 'Llama 3.2':('2024-09-25','https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/'),
 'Llama 3.3':('2024-12-06','https://github.com/meta-llama/llama-models/blob/main/models/llama3_3/MODEL_CARD.md'),
 'Llama 4':('2025-04-05','https://github.com/meta-llama/llama-models/blob/main/models/llama4/MODEL_CARD.md'),
 'Qwen1.5':('2024-02-04','https://qwenlm.github.io/blog/qwen1.5/'),
 'Qwen2':('2024-06-07','https://qwenlm.github.io/blog/qwen2/'),
 'Qwen2.5':('2024-09-19','https://qwenlm.github.io/blog/qwen2.5/'),
 'Qwen3':('2025-04-29','https://qwenlm.github.io/blog/qwen3/'),
 'Qwen3.5':('2026-02-16','https://github.com/QwenLM/Qwen3.8/blob/main/README.md'),
 'Qwen3.6':('2026-04-16','https://github.com/QwenLM/Qwen3.8/blob/main/README.md'),
 'Qwen3.8':('2026-08-12','https://github.com/QwenLM/Qwen3.8/blob/main/README.md'),
 'Gemma (first release)':('2024-02-21','https://blog.google/innovation-and-ai/technology/developers-tools/gemma-open-models/'),
 'Gemma 2':('2024-06-27','https://blog.google/innovation-and-ai/technology/developers-tools/google-gemma-2/'),
 'Gemma 3':('2025-03-12','https://blog.google/innovation-and-ai/technology/developers-tools/gemma-3/'),
 'Mistral 7B (version unknown)':('2023-09-27','https://mistral.ai/news/announcing-mistral-7b/'),
 'Mistral v0.1':('2023-09-27','https://mistral.ai/news/announcing-mistral-7b/'),
 'Mixtral':('2023-12-11','https://mistral.ai/news/mixtral-of-experts/'),
 'DeepSeek V2':('2024-05-06','https://github.com/deepseek-ai/DeepSeek-V2'),
 'DeepSeek V3':('2024-12-26','https://api-docs.deepseek.com/news/news1226/'),
 'DeepSeek R1':('2025-01-20','https://api-docs.deepseek.com/news/news250120/'),
 'DeepSeek-VL2':('2024-12-13','https://github.com/deepseek-ai/DeepSeek-VL2'),
}
QWEN_RELEASE_NOTES='https://github.com/QwenLM/Qwen3.8/blob/main/README.md'
def dates(label,m):
    release=m.get('release'); cp=m.get('base_checkpoint') or ''; raw=(label or '').lower()
    gen=GENERATION_DATES.get(release)
    checkpoint=None
    # Only explicit variants in publisher's documented launch, not arbitrary inferred sizes.
    # Llama 3 / 3.1 / 4 model cards explicitly give one release date for named checkpoints;
    # confirm the model label is a simple known base or instruct member, not a derived checkpoint.
    simple=not re.search(r'(?i)(?:nemotron|distill|finetun|post-trained|dflash|\+| and |\br1\b|\b2507\b)',raw)
    if simple and release in ('Llama 3','Llama 3.1','Llama 4') and cp and gen:
        if re.fullmatch(r'Llama-(?:3|3\.1|4)-(?:8B|70B|405B|SCOUT|MAVERICK)(?:-Instruct|-Base)?',cp): checkpoint=gen
    if simple and cp=='Llama-3.3-70B-Instruct':checkpoint=GENERATION_DATES['Llama 3.3']
    # The first Llama 3.2 announcement covers original 1/3B text and 11/90B vision variants,
    # not later on-device quantized checkpoints, so retain generation date only.
    if cp=='DeepSeek-V2-Lite':checkpoint=('2024-05-16','https://github.com/deepseek-ai/DeepSeek-V2')
    elif release=='DeepSeek V3' and re.search(r'(?i)deepseek[- ]?v3[- ]?0324',raw):checkpoint=('2025-03-25','https://api-docs.deepseek.com/news/news250325/')
    elif release=='DeepSeek R1' and re.search(r'(?i)deepseek[- ]?r1[- ]?0528',raw):checkpoint=('2025-05-28','https://api-docs.deepseek.com/news/news250528/')
    elif cp=='Mixtral-8x22B':checkpoint=('2024-04-17','https://mistral.ai/news/mixtral-8x22b/')
    elif cp=='Mixtral-8x7B':checkpoint=GENERATION_DATES['Mixtral']
    # Qwen generations launch in waves; variant dates are specific to the released sizes.
    if m.get('provider')=='Alibaba / Qwen':
        exact=[
           (r'Qwen3\.5-397B-A17B','2026-02-16'),
           (r'Qwen3\.5-(?:122B-A10B|35B-A3B|27B)','2026-02-24'),
           (r'Qwen3\.5-(?:9B|4B|2B|0\.8B)','2026-03-02'),
           (r'Qwen3\.6-35B-A3B','2026-04-16'),
           (r'Qwen3\.6-27B','2026-04-22'),
           (r'Qwen3\.8-2\.4T-A95B','2026-08-12'),
           (r'Qwen3\.8-27B','2026-08-14'),
           (r'Qwen3-NEXT-80B-A3B','2025-09-11'),
        ]
        for pattern,d in exact:
            if re.fullmatch(pattern,cp):checkpoint=(d,QWEN_RELEASE_NOTES);break
        if re.fullmatch(r'Qwen2\.5-VL-(?:3B|7B|72B)(?:-Instruct|-Base)?',cp):
            checkpoint=('2025-01-28','https://github.com/QwenLM/Qwen3-VL')
        elif re.fullmatch(r'Qwen2\.5-VL-32B(?:-Instruct)?',cp):checkpoint=('2025-03-25','https://github.com/QwenLM/Qwen3-VL')
        elif re.fullmatch(r'Qwen1\.5-MoE-A2\.7B(?:-Chat)?',cp):checkpoint=('2024-03-28','https://qwenlm.github.io/blog/qwen-moe/')
        elif re.fullmatch(r'Qwen3-VL-(?:2B|32B)-(?:Instruct|Thinking)',cp):checkpoint=('2025-10-21','https://github.com/QwenLM/Qwen3-VL')
        elif re.fullmatch(r'Qwen3-VL-(?:4B|8B)-(?:Instruct|Thinking)',cp):checkpoint=('2025-10-15','https://github.com/QwenLM/Qwen3-VL')
        elif re.fullmatch(r'Qwen3-VL-30B-A3B-(?:Instruct|Thinking)',cp):checkpoint=('2025-10-04','https://github.com/QwenLM/Qwen3-VL')
        elif re.fullmatch(r'Qwen3-VL-235B-A22B-(?:Instruct|Thinking)',cp):checkpoint=('2025-09-23','https://github.com/QwenLM/Qwen3-VL')
        elif re.fullmatch(r'Qwen2\.5-CODER-(?:1\.5B|7B)(?:-Base)?',cp):
            checkpoint=('2024-09-19','https://qwenlm.github.io/blog/qwen2.5-coder/')
        elif re.fullmatch(r'Qwen3\.8[- ]Flash[- ]Next',label or '',re.I):
            checkpoint=('2026-08-26','https://github.com/QwenLM/Qwen4/blob/main/README.md')
        # Initial Qwen3 base/posttrained sizes, but no later tuned/derived alias.
        elif simple and re.fullmatch(r'Qwen3-(?:0\.6B|1\.7B|4B|8B|14B|32B|30B-A3B|235B-A22B)(?:-Base)?',cp):
            checkpoint=GENERATION_DATES['Qwen3']
    # Explicitly scoped date: original base lineage, not a quantized/distilled artifact date.
    # The old year is preserved; prefer verified variant year, then prior evidence, then generation year.
    def put(prefix,value):
        m[prefix+'_date']=value[0] if value else None
        m[prefix+'_source']=value[1] if value else None
        m[prefix+'_precision']='day' if value and len(value[0])==10 else 'month' if value and len(value[0])==7 else 'year' if value else None
    put('generation',gen);put('checkpoint',checkpoint)
    if checkpoint:m['browse_year']=int(checkpoint[0][:4]);m['browse_year_scope']='documented checkpoint release'
    elif m.get('year') is not None:m['browse_year']=m['year'];m['browse_year_scope']='prior base-lineage year metadata'
    elif gen:m['browse_year']=int(gen[0][:4]);m['browse_year_scope']='generation launch year (variant unverified)'
    else:m['browse_year']=None;m['browse_year_scope']='unknown'


def alias_metadata(label,m):
    """V1: syntactic aliases only, based on a known model registry name.
    Do not equate missing suffix with Base/Instruct, remove quantization suffixes,
    infer membership from size, or combine different checkpoints.
    Return a canonical browsing key only if exact normalized spelling is accepted.
    """
    raw=label or ''
    cp=m.get('base_checkpoint') or ''
    provider=m.get('provider')
    # Official namespaces only: an unrelated uploader is not a base-model identity.
    namespaces={'Meta':{'meta-llama'},'Alibaba / Qwen':{'qwen'},'Google':{'google'},'Mistral AI':{'mistralai'},'DeepSeek':{'deepseek-ai'}}
    text=raw.strip()
    if '/' in text:
        prefix,text=text.split('/',1)
        if prefix.lower() not in namespaces.get(provider,set()):return None,None,'raw label; uploader not canonical namespace'
    def norm(t):
        return re.sub(r'[-_\s]+','',t).lower()
    t=norm(text)
    c=norm(cp)
    if provider=='Meta' and t.startswith('metallama'): t=t[4:]
    # Original LLaMA is historically printed without a version. 30B is not asserted to be 33B.
    if provider=='Meta' and re.fullmatch(r'Llama-1-(?:7B|13B|33B|65B)',cp):
        if t==c.replace('llama1','llama',1):t=c
    if not c or not t or re.search(r'\(|\+|\s+and\s+|unspecified|unknown',cp,re.I) or not m.get('release'):
        return None,None,'raw label; no verified comparable canonical spelling'
    if t!=c:return None,None,'raw label; distinct suffix or unverified alias'
    if provider not in namespaces:return None,None,'raw label; provider not in verified canonical namespace list'
    # These canonical names were assigned by prior source-linked registry, but some
    # Qwen labels have unknown exact size/release verification. Require explicit
    # base checkpoint, official family source, and either date/year or known generation.
    # All groups share same exact canonical text; no score or checkpoint equivalence beyond spelling.
    # Flagship releases documented in linked first-party announcements/model cards.
    # Unknown sizes, future suffixes, and noncanonical shorthand stay available as raw.
    if provider=='Alibaba / Qwen':
        official=(
          r'Qwen1\.5-(?:0\.5B|1\.8B|4B|7B|14B|72B)(?:-Chat|-Base)?',
          r'Qwen1\.5-MoE-A2\.7B(?:-Chat)?',
          r'Qwen2-(?:0\.5B|1\.5B|7B|57B-A14B|72B)(?:-Instruct|-Base)?',
          r'Qwen2\.5-(?:0\.5B|1\.5B|3B|7B|14B|32B|72B)(?:-Instruct|-Base)?',
          r'Qwen2\.5-(?:VL-(?:3B|7B|32B|72B)|MATH-(?:1\.5B|7B|72B)|CODER-(?:1\.5B|7B|32B))(?:-Instruct|-Base)?',
          r'Qwen3-(?:0\.6B|1\.7B|4B|8B|14B|32B|30B-A3B|235B-A22B)(?:-Base)?',
          r'Qwen3-(?:4B|30B-A3B|235B-A22B)-(?:Instruct|Thinking)-2507',
          r'Qwen3-NEXT-80B-A3B(?:-Instruct|-Thinking)?',
          r'Qwen3-VL-(?:2B|4B|8B|32B|30B-A3B|235B-A22B)-(?:Instruct|Thinking)',
          r'Qwen3-CODER-(?:30B-A3B|480B-A35B)-Instruct',
          r'Qwen3\.5-(?:0\.8B|2B|4B|9B|27B|35B-A3B|122B-A10B|397B-A17B)',
          r'Qwen3\.6-(?:27B|35B-A3B)',
          r'Qwen3\.8-(?:27B|2\.4T-A95B)',
        )
        if not any(re.fullmatch(pattern,cp) for pattern in official):return None,None,'raw label; release size or variant not in verified initial registry'
    if provider=='Meta' and m.get('release')=='Llama 1' and '30B' in cp:return None,None,'raw label; initial 30B vs 33B naming not reconciled'
    return provider+'|'+cp,cp,'exact normalized official-name spelling (case, separator, allowed namespace only)'

def clean_variant(m):
    v=m.get('variant')
    if not v:return None
    v=v.replace(' · tuning unspecified','').replace(' · reported label (checkpoint unresolved)','')
    v=v.replace(' · IT (reported label)',' · IT').replace(' · Inst. (reported label)',' · Inst.')
    v=v.replace(' (version unknown)','')
    return v

def coverage(models):
    data=[classify(label) for label,n in models]
    for (label,_),meta in zip(models,data):
        meta['release'],meta['variant']=release_variant(label,meta)
        dates(label,meta)
        meta['canonical_key'],meta['canonical_name'],meta['alias_rule']=alias_metadata(label,meta)
        meta['variant']=clean_variant(meta)
    counts=collections.defaultdict(lambda:[0,0])
    for (_,n),x in zip(models,data):
        a=counts[x['provider'] or 'Unknown provider'];a[0]+=1;a[1]+=n
    return data,sorted([[k,*v] for k,v in counts.items()],key=lambda x:-x[2])