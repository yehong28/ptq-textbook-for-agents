/* Run with Node, KaTeX, Playwright and Chrome. See README.md. */
'use strict';
const fs = require('node:fs'), path = require('node:path');
const katex = require('katex');
const here = __dirname, root = path.resolve(here,'../../../..');
const out = path.join(root,'output');
fs.mkdirSync(path.join(out,'pdf'), {recursive:true});
const htmlPath = path.join(out,'ptq-chapters.html');
const pdfPath = path.join(out,'pdf/ptq-chapters.pdf');
const dist = path.dirname(require.resolve('katex'));
const read = p=>fs.readFileSync(p,'utf8').replaceAll('\r','');
const local = p=>read(path.join(here,p));
const data = (base,file,type)=>'data:'+type+';base64,'+fs.readFileSync(path.join(base,file)).toString('base64');
const fonts = read(path.join(dist,'katex.min.css')).replace(/src:[^;}]+/g,rule=>{
    const match=rule.match(/url\((fonts\/[^)]+\.woff2)\)/);
    if(!match) throw Error(rule);
    return 'src:url('+data(dist, match[1], 'font/woff2')+') format("woff2")';
});
const license = read(path.join(dist,'../LICENSE'));
const esc = s=>s.replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const math = (s,displayMode=false)=>katex.renderToString(s,{displayMode,strict:'ignore',throwOnError:true,trust:false});
function inline(s) {
    const chunks = s.split(/(\$[^\n$]+\$|\x60[^\x60]+\x60|\[[^\]\n]+\]\([^)]+\)|\*\*[^*]+\*\*|\*[^*]+\*)/g);
    return chunks.map((t,i)=>{
        if(i%2===0) {
            if(t.includes('$')||t.includes('\x60')||t.includes('](')) throw Error('Unparsed markup in '+s);
            return esc(t);
        }
        if(t[0]==='$') return math(t.slice(1,-1));
        if(t[0]==='\x60') return '<code>'+esc(t.slice(1,-1))+'</code>';
        if(t[0]==='[') {
            const [,txt,file] = t.match(/^\[([^\]]+)\]\((.+)\)$/);
            if(file.startsWith('https://')) return '<a href="'+esc(file)+'" target="_blank" rel="noopener noreferrer">'+inline(txt)+'</a>';
            if(!file.startsWith('examples/')) throw Error(file);
            return '<a class="download" href="'+data(here,file,'text/plain;charset=utf-8')+'" download="'+path.basename(file)+'">'+inline(txt)+'</a>';
        }
        if(t.startsWith('**')) return '<strong>'+inline(t.slice(2,-2))+'</strong>';
        return '<em>'+inline(t.slice(1,-1))+'</em>';
    }).join('');
}
function table(s) {
    const [labels,rule,...rows]=s.split('\n').map(line=>line.trim().slice(1,-1).split('|').map(cell=>cell.trim()));
    const tr=(tag,values)=>{
        if(values.length!==labels.length) throw Error('Malformed table in '+s);
        return '<tr>'+values.map((v,i)=>'<'+tag+(tag==='th'?' scope="col"':'')+(rule[i].endsWith(':')?' class="number"':'')+'>'+inline(v)+'</'+tag+'>').join('')+'</tr>';
    };
    return '<div class="table"><table><thead>'+tr('th',labels)+'</thead><tbody>'+rows.map(v=>tr('td',v)).join('')+'</tbody></table></div>';
}
const chapters=[
 [1,'weights','Which way should a weight round when two input channels tend to move together?'],
 [4,'reconstruction','Can a layer repair an error it inherited from an earlier layer?'],
 [8,'mixed-precision','Which weights are worth an extra bit, and when can restoring a weight make the answer worse?'],
 [12,'experts','How much does an expert’s error matter after the router combines several outputs?']
].map(([n,slug,question])=>{
    const num=String(n).padStart(2,'0'), id='c'+n;
    const code=[];
    const blocks=local(num+'-'+slug+'.md').replace(/\x60{3}python\n([\s\S]+?)\n\x60{3}/g,(_,s)=>'CODE_'+(code.push(s)-1)).trim().split(/\n\n+/);
    const title=blocks.shift().slice(2), headings=[], text=[];
    let i=0;
    for(const b of blocks) {
        if(b.startsWith('#')) {
            const [,hash,label]=b.match(/^(#{2,4}) (.+)$/), level=hash.length;
            const anchor=id+'-'+(level===2?label.toLowerCase().replaceAll(' ','-'):'s'+(++i));
            if(level<=3) headings.push({level,label,anchor});
            text.push('<h'+level+' id="'+anchor+'">'+inline(label)+'</h'+level+'>');
        } else if(b.startsWith('> “')) {
            const [words,source]=b.slice(2).split('\n>\n> ');
            if(!source||!source.startsWith('[Reviewer '))throw Error('Missing reviewer attribution');
            const quote=inline(words).replace(/<strong>(.*?)<\/strong>/g,'<mark><strong>$1</strong></mark>');
            text.push('<blockquote class="review"><div>'+quote+'</div><cite>'+inline(source)+'</cite></blockquote>');
        } else if(b.startsWith('![')) {
            const [,caption,src]=b.match(/^!\[([^\]]+)\]\((.+)\)$/);
            const [,w,h]=local(src).match(/width="(\d+)" height="(\d+)"/);
            const alt=local(src).match(/<title>(.+)<\/title>/)[1];
            text.push('<figure><div class="drawing"><img alt="'+alt+'" width="'+w+'" height="'+h+'" src="'+data(here,src,'image/svg+xml')+'"></div><figcaption>'+esc(caption).replace(/^(Figure [\d.]+)/,'<b>$1</b>')+'</figcaption></figure>');
        } else if(b.startsWith('$$')) {
            text.push('<div class="eq">'+math(b.slice(2,-2),true)+'</div>');
        } else if(b.startsWith('|')) text.push(table(b));
        else if(b.startsWith('CODE_')) text.push('<pre><code>'+esc(code[Number(b.slice(5))])+'</code></pre>');
        else {
            if(b.includes('\n')) throw Error(b);
            text.push('<p'+(b.includes('](examples/')?' class="companion"':'')+'>'+inline(b)+'</p>');
        }
    }
    const body='<article id="'+id+'"><header><span class="kicker">Chapter '+num+'</span><h1>'+esc(title)+'</h1></header>'+text.join('\n')+'</article>';
    return {n,num,id,title,question,headings,body};
});
const nav=chapters.map(c=>`
<details id="nav-`+c.id+`">
 <summary><b>`+c.num+`</b>`+esc(c.title)+`</summary>
 <a class="l2" href="#`+c.id+`">Opening example</a>`+
 c.headings.map(h=>'<a class="l'+h.level+'" href="#'+h.anchor+'">'+esc(h.label)+'</a>').join('')+'</details>').join('');
const contents=chapters.map(c=>`
<section><a href="#`+c.id+`"><b>`+c.num+`</b><strong>`+esc(c.title)+`</strong></a>
<p>`+esc(c.question)+`</p><div class="jump"><a href="#`+c.id+`-core">Core</a><a href="#`+c.id+`-methods">Methods</a><a href="#`+c.id+`-negative-results">Negative results</a></div></section>`).join('');
const pages=chapters.map(c=>'#'+c.id+'{page:'+c.id+'}@page '+c.id+'{@top-right{content:"'+c.num+'    /    '+c.title+'"}}').join('\n');
const html=`<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Post-Training Quantization · Chapters 1, 4, 8 and 12</title>
<!-- KaTeX\n`+license+` -->
<style>`+fonts+'\n'+local('reader.css')+'\n@media print{'+pages+`}</style></head><body>
<button id="toggle" type="button" aria-expanded="false" aria-controls="index">☰ &nbsp; Contents</button>
<nav id="index" aria-label="Contents"><a class="home" href="#contents">Post-Training<br>Quantization</a>`+nav+`</nav>
<main>
<div id="contents"><span class="kicker">Quantization of language models &nbsp; / &nbsp; Book I</span>
<h1>Post-Training Quantization</h1>
<p class="legend">Selected chapters</p>
`+contents+`
<footer>Each chapter opens with a worked example. <b>Core</b> covers the seminal papers. <b>Methods</b> traces how they evolved. <b>Negative results</b> tests their limits. <span class="web">Download the Python examples at the end of each chapter.</span></footer>
</div>
`+chapters.map(c=>c.body).join('\n')+`
</main><script>
const btn=document.querySelector('#toggle'), nav=document.querySelector('#index');
function menu(open){btn.setAttribute('aria-expanded',String(open));nav.classList.toggle('show',open)}
btn.onclick=()=>menu(!nav.classList.contains('show'));
nav.addEventListener('click',e=>{if(e.target.closest('a'))menu(false)});
document.addEventListener('keydown',e=>{if(e.key==='Escape')menu(false)});
const sections=Array.from(document.querySelectorAll('article,h2,h3'));
let selected=null;
function sync(){
 const here=sections.filter(el=>el.getBoundingClientRect().top<100).pop();
 if(here===selected)return;
 selected=here;
 const old=nav.querySelector('[aria-current]');
 if(old)old.removeAttribute('aria-current');
 if(!here)return;
 const link=nav.querySelector('a[href="#'+here.id+'"]');
 if(!link)return;
 link.setAttribute('aria-current','location');
 for(const item of nav.querySelectorAll('details'))item.open=item.contains(link);
 if(nav.clientHeight && !nav.matches(':hover')){
 const box=link.getBoundingClientRect();
 if(box.top<nav.getBoundingClientRect().top+12||box.bottom>innerHeight-12)nav.scrollTop+=box.top-innerHeight*.36;
 }
}
window.addEventListener('scroll',sync,{passive:true});sync();
</script></body></html>`;
fs.writeFileSync(htmlPath,html);
console.log('HTML',htmlPath);
async function print() {
 const {chromium}=require('playwright');
 const browser=await chromium.launch({channel:process.env.PRINT_BROWSER||'chrome',headless:true,args:['--disable-background-networking','--disable-sync']});
 try {
    const page=await browser.newPage({offline:true});
    page.on('pageerror',e=>console.error(e));
    await page.emulateMedia({media:'print'});
    await page.goto(require('node:url').pathToFileURL(htmlPath).href);
    console.log(await page.evaluate(async ()=>{
        await document.fonts.ready;
        for(const a of document.querySelectorAll('a[download]'))a.removeAttribute('href');
        for(const el of document.querySelectorAll('.eq, pre, .table')){
            if(el.scrollWidth>el.clientWidth+1) el.style.fontSize=(parseFloat(getComputedStyle(el).fontSize)*el.clientWidth/(el.scrollWidth+3))+'px';
        }
        const large=Array.from(document.querySelectorAll('main *')).filter(el=>el.clientWidth>0&&el.scrollWidth>el.clientWidth+2&&el.matches('p,.eq,pre,.table,figcaption')).map(el=>el.outerHTML.slice(0,60));
        return {wide:large,figures:Array.from(document.images).filter(img=>img.naturalWidth>0).length,equations:document.querySelectorAll('.katex').length};
    }));
    // The printed contents use the actual PDF destinations, including chapter breaks.
    const {PDFDocument,PDFName,PDFHexString}=require('pdf-lib');
    const opts={preferCSSPageSize:true,printBackground:true,outline:true,tagged:true};
    const pageNumbers=async pdf=>{
        const doc=await PDFDocument.load(pdf,{updateMetadata:false});
        const refs=doc.getPages().map(p=>p.ref.toString());
        const dest=doc.catalog.lookup(PDFName.of('Dests'));
        const numbers={};
        for(const c of chapters)for(const suffix of ['-core','-methods','-negative-results']){
            const key=c.id+suffix;
            const target=dest.lookup(PDFName.of(key)).get(0).toString();
            const n=1+refs.indexOf(target);
            if(n<2)throw Error('Missing printed page for '+key);
            numbers[key]=n;
        }
        return numbers;
    };
    const numbers=await pageNumbers(await page.pdf(opts));
    await page.evaluate(nums=>{
        for(const link of document.querySelectorAll('.jump a')){
            const folio=document.createElement('span');
            folio.className='folio';
            folio.textContent='p. '+nums[link.hash.slice(1)];
            link.appendChild(folio);
        }
    },numbers);
    const final=await page.pdf(opts);
    if(JSON.stringify(numbers)!==JSON.stringify(await pageNumbers(final)))throw Error('Unstable pagination');
    // Chrome may duplicate a bookmark label at a page break or join words
    // across a line break. Keep its destinations but use the HTML titles.
    const titles=await page.evaluate(()=>Array.from(document.querySelectorAll('main h1,main h2,main h3,main h4'),h=>{
        const article=h.closest('article');
        if(h.tagName==='H1'&&article)return 'Chapter '+article.id.slice(1)+'  ·  '+h.textContent;
        return h.textContent;
    }));
    const doc=await PDFDocument.load(final,{updateMetadata:false});
    let count=0;
    function retitle(parent){
        let item=parent.lookup(PDFName.of('First'));
        while(item){
            if(count===titles.length)throw Error('Unexpected bookmark');
            item.set(PDFName.of('Title'),PDFHexString.fromText(titles[count++]));
            retitle(item);
            item=item.lookup(PDFName.of('Next'));
        }
    }
    retitle(doc.catalog.lookup(PDFName.of('Outlines')));
    if(count!==titles.length)throw Error('Missing bookmark');
    const saved=await doc.save();
    if(JSON.stringify(numbers)!==JSON.stringify(await pageNumbers(saved)))throw Error('Bookmarks changed pagination');
    fs.writeFileSync(pdfPath,saved);
    console.log('Contents',numbers);
    console.log('PDF',pdfPath);
 } finally {await browser.close();}
}
if(!process.argv.includes('--html-only')) print().catch(e=>{console.error(e);process.exitCode=1;});
