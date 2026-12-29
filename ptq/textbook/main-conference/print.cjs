// Usage: node ptq/textbook/main-conference/print.cjs [--preview]
const {chromium}=require('playwright');
const path=require('node:path'),fs=require('node:fs'),{pathToFileURL}=require('node:url');
const preview=process.argv.includes('--preview');
const dir=path.resolve(preview?'tmp':'output');
const src=pathToFileURL(path.join(dir,'main-conference.html')).href;
(async()=>{
 const b=await chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking','--disable-sync']});
 try {
  const p=await b.newPage({viewport:{width:1320,height:1010}});
  const errors=[]; p.on('pageerror',e=>errors.push(e.message));
  await p.goto(src);
  await p.evaluate(()=>document.fonts.ready);
  if(errors.length)throw Error(errors.join('; '));
  await p.screenshot({path:'tmp/book-reader.png'});
  await p.emulateMedia({media:'print'});
  await p.addStyleTag({content:
  '@page{size:648pt 928pt;margin:0}body{background:white;color:#1e3031;-webkit-print-color-adjust:exact;print-color-adjust:exact}'+
  '.leaf{width:648pt;height:927pt;position:relative;padding:36pt 51pt 0;break-before:page;break-inside:avoid;font:13.4pt/1.38 Georgia,serif}'+
  '.leaf:first-of-type{break-before:auto}.leaf article{padding:15pt 0 0;border-top:1.4pt solid #126455;break-before:auto;scroll-margin:0}'+
  '.running,.bottom{display:flex;justify-content:space-between;gap:10pt;font:10pt/1.3 "Segoe UI",sans-serif;color:#46605d;padding:0 0 8pt}'+
  '.bottom{position:absolute;bottom:24pt;left:51pt;right:51pt;padding:8pt 0 0;border-top:1px solid #ccd6d1}.runner{max-width:87%}'+
  '.leaf h4{font:normal 1.58em/1.13 Georgia,serif;margin:.32em 0}.leaf .author{font:0.82em/1.32 "Segoe UI",sans-serif;margin:0 0 .76em}'+
  '.leaf .folio{font-size:.77em}.leaf h5{font:600 .89em/1.25 "Segoe UI",sans-serif;margin:1em 0 .35em}.leaf p{max-width:none;font:inherit;margin:.33em 0 .58em}'+
  '.leaf .interpretation,.leaf blockquote{margin:.85em 0 0;padding:.72em 1em .32em}.leaf blockquote{padding:0 .95em;font-size:.94em}.leaf .interpretation h5{margin:0}'+
  '.leaf footer{font:10pt/1.2 "Segoe UI",sans-serif;margin-top:1.05em}.leaf a{text-decoration:none}.leaf h5 small{font-size:.88em}'+
  '.directory h1{font-size:34pt;margin:4pt 0 11pt;border-top:2pt solid #126455;padding-top:18pt}.directory p{font-size:13pt;line-height:1.46}'+
  '.directory nav{display:grid;grid-template-columns:1fr 1fr;gap:25pt;margin-top:20pt}.directory h2{font:600 12pt/1.3 "Segoe UI",sans-serif;color:#90482d;margin:10pt 0 6pt}'+
  '.directory nav a{display:grid;grid-template-columns:17pt 1fr 22pt;gap:4pt;border-bottom:1px solid #d8dfd9;padding:3.9pt 0;font:10.6pt/1.28 "Segoe UI",sans-serif}'+
  '.directory nav a span:last-child{text-align:right}.directory .note{border-left:2px solid #90482d;padding-left:10pt;color:#53463a;margin-top:22pt;font-size:11.5pt}'+
  '.directory h2 small{font-weight:400}.leaf div p:last-child{margin-bottom:.28em}'});
  const result=await p.evaluate(()=>{
   const all=(s,e=document)=>[...e.querySelectorAll(s)],one=(s,e=document)=>e.querySelector(s);
   const div=(name,html='')=>{const e=document.createElement('div');e.className=name;e.innerHTML=html;return e};
   const cover=div('leaf directory','<div class="running"><span>QUANTIZATION OF LANGUAGE MODELS</span><span>Contents</span></div><h1>Conference papers</h1>'+
    '<p>469 papers from the published library, including 264 from ICML and 205 from NeurIPS. Each study occupies one page. Choose a chapter below or use the bookmarks to find a paper by title.</p><nav><div></div><div></div></nav>');
   const col=all('nav > div',cover);
   const chaps=all('.chapter'),leaves=[cover],toc=[],insert=[];
   let prev='';
   for(const c of chaps){
    const v=c.id[0],n=c.id.slice(1),t=one('h3',c).textContent,book=one('h2',c.parentNode).textContent;
    const side=col[Number(v==='a'||(v==='t'&&(Number(n)>3)))];
    const label=v==='a'?'Appendix':v==='t'?'Book II':'Book I';
    if(v!==prev){
     toc.push([1,label+' · '+book,leaves.length+1]);prev=v;
     side.append(div('','<h2>'+label+' <small>· '+(v==='p'?'Post-training':v==='t'?'Training and fine-tuning':'Related studies')+'</small></h2>'))
    }else if(!side.children.length)side.append(div('','<h2>Book II <small>· continued</small></h2>'));
    const heading=label+' · '+n+' · '+t;
    toc.push([2,t,leaves.length+1]);
    let a=document.createElement('a');
    a.href='#'+c.id;
    a.innerHTML='<span>'+n+'</span><span></span><span>'+(leaves.length+1)+'</span>';a.children[1].textContent=t;side.append(a);
    const arts=all('article',c);
    for(const [i,art] of arts.entries()){
     const page=leaves.length+1;toc.push([3,one('h4',art).textContent,page]);
     const leaf=div('leaf','<div class="running"><span class="runner"></span><span>'+String(i+1)+' / '+arts.length+'</span></div>');
     one('.runner',leaf).textContent=heading;
     if(!i)leaf.id=c.id;
     const old=one('.folio a',art);old.replaceWith(document.createTextNode(old.textContent));
     for(let l of all('a.offline',art))l.remove();
     leaf.append(art);
     leaf.append(div('bottom','<a href="#contents">Conference papers &nbsp; / &nbsp; Contents</a><span>'+page+'</span>'));
     leaves.push(leaf);
    }
   }
   cover.id='contents';
   cover.append(div('note','The page references inside each study point to physical pages of the original PDF. We paraphrase selected sections. Green passages in quotation marks are manuscript excerpts, with omissions marked by an ellipsis. The shaded paragraph gives our interpretation. We chose which results to discuss and how to group the papers.'));
   cover.append(div('bottom','<span>ICML &nbsp; · &nbsp; NeurIPS</span><span>1</span>'));
   document.body.replaceChildren(...leaves);
   let candidates=leaves.slice(1);
   function oversize(l){return l.children[1].getBoundingClientRect().bottom+17>l.lastChild.getBoundingClientRect().top}
   if(cover.children[4].getBoundingClientRect().bottom>cover.lastChild.getBoundingClientRect().top-10)throw Error('Contents overflow');
   for(let x=137;x>=98;x-=3){
    for(const l of candidates)l.style.fontSize=(x/10)+'pt';
    candidates=candidates.filter(oversize);
    if(!candidates.length)break;
   }
   if(candidates.length)throw Error('Paper overflow '+candidates.map(x=>one('article',x).id));
   const manifest=leaves.slice(1).map(l=>({id:one('article',l).id,font:l.style.fontSize,blocks:all('h4,article p',l).map(el=>el.textContent)}));
   return {toc,manifest};
  });
  const f=path.resolve('tmp/conference-print');
  fs.writeFileSync(f+'.json',JSON.stringify(result));
  console.log(result.manifest.length+' papers',result.manifest.reduce((m,x)=>(m[x.font]=(m[x.font]||0)+1,m),{}));
  await p.pdf({path:f+'.pdf',preferCSSPageSize:true,printBackground:true,tagged:false,timeout:180000});
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
