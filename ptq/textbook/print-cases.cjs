/* Run after contents.py with Playwright and Chrome, using the chapter build dependencies. */
'use strict';
const fs=require('node:fs'), path=require('node:path'), {pathToFileURL}=require('node:url');
const out=path.resolve(__dirname,'../../output');
const {chromium}=require('playwright');
async function printCases(reviewsOnly){
  const browser=await chromium.launch({channel:process.env.PRINT_BROWSER||'chrome',headless:true,
    args:['--disable-background-networking','--disable-sync']});
  try {
    const page=await browser.newPage({viewport:{width:581,height:830}});
    await page.goto(pathToFileURL(path.join(out,'negative-results.html')).href+(reviewsOnly?'#iclr':''));
    await page.emulateMedia({media:'print'});
    await page.addStyleTag({content:
      '@page{size:7.5in 10in;margin:.68in .72in .67in;'+
      '@top-left{content:"QUANTIZATION OF LANGUAGE MODELS";font:600 7.4pt "Segoe UI",sans-serif;color:#006758;letter-spacing:.6pt}'+
      '@top-right{content:"Negative results     /     Books I and II";font:8.8pt Cambria,serif;color:#50666b}'+
      '@bottom-right{content:counter(page);font:10pt Cambria,serif;color:#18333b}}'+
      '@page:first{@top-left{content:none}@top-right{content:none}@bottom-right{content:none}}'+
      'body{width:100%;print-color-adjust:exact}.toolbar{display:none}'+
      'header{break-after:page}.eyebrow{margin-top:10pt}.eyebrow span+span{display:none}'+
      'h1{font-size:27pt;margin:15pt 0 8pt}header p{font-size:12pt;line-height:1.3;margin:0 0 10pt}'+
      '.book{font:600 10pt "Segoe UI",sans-serif;color:var(--rust);margin:11pt 0 5pt}'+
      '.row{display:flex;font:10.5pt/1.22 Cambria,serif;gap:8pt;border-bottom:.4pt solid #dde5e1;padding:.6pt 0}'+
      '.row span:first-child{width:14pt;color:var(--rust)}.row span:last-child{margin-left:auto;color:var(--dim)}'+
      '.note{font:9.7pt/1.4 "Segoe UI",sans-serif;margin:15pt 0 0;color:var(--dim)}'+
      'article{border-top:1.4pt solid var(--sea);padding:9pt 0 3pt;break-inside:avoid}'+
      '.start{break-before:page}.paired{height:4.36in}aside{display:flex;justify-content:space-between;gap:10pt;align-items:baseline}'+
      '.source{font-size:8pt;line-height:1.3;letter-spacing:.04em;white-space:nowrap}'+
      'aside a{font:9.2pt/1.32 "Segoe UI",sans-serif;color:var(--dim);text-align:right;margin:0}'+
      'h2{font:bold 15.5pt/1.13 Cambria,serif;letter-spacing:-.01em;margin:9pt 0 5pt}'+
      'article p{font:11.5pt/1.37 Cambria,serif;margin:5pt 0}article p.test{margin:6pt 0 0;padding-left:8pt}'+
      '.study p,.study .idea{font-size:12pt;line-height:1.4;margin:8pt 0}.study>div{display:flow-root}.study>div>:last-child{margin-bottom:0}'+
      '.study .subtopic{font:bold 14pt/1.21 Cambria,serif;color:var(--sea);margin:12pt 0 6pt}.study .review{break-inside:avoid}'+
      '.study h2{margin:8pt 0 5pt;font-size:17pt}.study .idea{margin:6pt 0 8pt}'+
      '.study .group{font-size:9pt;line-height:1.3;margin-top:0;color:#006758;font-weight:bold;text-align:right}'+
      '.study aside a{display:none}.study .review{margin:7pt 0;padding:6pt 9pt}'+
      '.study .review div{font-size:11.8pt;line-height:1.28}.study .review cite{margin-top:6pt}'+
      '.study .evidence{margin-top:8pt}.study .comparison{margin:7pt 0}.study .paper-title a{color:#006758}'+
      'article .review cite a,.evidence a,.note a{text-decoration:underline;text-underline-offset:1pt}'+
      '.short .row{padding:3pt 0;line-height:1.25;font-size:11pt}.short .book{margin-top:14pt}'+
      '.short .row span:last-child{white-space:nowrap}.short .row span:first-child{flex-shrink:0}'
    });
    const report=await page.evaluate(async short=>{
      await document.fonts.ready;
      const header=document.querySelector('header'),main=document.querySelector('main');
      const articles=[...main.children];
      const list=cases.filter(c=>!short||c.venue.startsWith('ICLR')).map(c=>({c,article:articles.find(x=>x.querySelector('h2').textContent===c.label)}));
      if(list.some(x=>!x.article)||new Set(list.map(x=>x.article)).size!==list.length)throw Error('Check case headings');
      if(short){
        document.body.classList.add('short');
        document.title=header.querySelector('h1').textContent='ICLR reviewers on quantization';
        header.querySelector('#intro').textContent='What made each idea worth trying? Follow the experiments through the review discussion, including the comparisons that authors added when reviewers challenged their conclusions.';
      }
      const add=(parent,tag,cls,words='')=>{
        const e=document.createElement(tag);e.className=cls;e.textContent=words;parent.append(e);return e;
      };
      // Measure the typeset blocks, then choose page boundaries over the whole
      // essay. A heading travels with its paragraph, a table stays intact, and
      // the model and benchmark rows stay together.
      function paginate(article,c){
        const contents=article.lastElementChild;
        const blocks=Array.from(contents.children);
        const follow=add(main,'article','study start continuation');
        const band=add(follow,'aside','');
        add(band,'div','source',c.brief.method+'   /   continued');
        add(band,'div','group',c.brief.group);
        add(follow,'div','');
        const first=article.getBoundingClientRect().top;
        const extra=follow.getBoundingClientRect().height;
        const rect=blocks.map(b=>b.getBoundingClientRect());
        follow.remove();
        const fits=Array(blocks.length+1);
        fits[0]={cost:0,stops:[]};
        for(let j=1;j<=blocks.length;j++){
          const prior=blocks[j-1],next=blocks[j];
          if(next&&(j<3||prior.matches('.subtopic')||next.matches('.evidence')||
             (prior.matches('.setting')&&next.matches('.setting'))))continue;
          for(let i=0;i<j;i++){
            if(!fits[i])continue;
            const height=rect[j-1].bottom-(i?rect[i].top-extra-parseFloat(getComputedStyle(blocks[i]).marginTop):first);
            if(height>808)continue;
            let cost=fits[i].cost+1e6+(808-height)**2*(next?1:0.64);
            if(next?.matches('.subtopic'))cost-=14000;
            if(next&&prior.matches('.comparison'))cost+=7500;
            if(next&&prior.matches('.setting')&&next.matches('.comparison'))cost+=11000;
            if(!fits[j]||fits[j].cost>cost)fits[j]={cost,stops:[...fits[i].stops,j]};
          }
        }
        if(!fits.at(-1))throw Error('No printable arrangement for '+c.label);
        const stops=fits.at(-1).stops;
        stops.forEach((stop,i)=>{
          if(!i)return;
          const part=follow.cloneNode(true);
          part.lastElementChild.append(...blocks.slice(stops[i-1],stop));
          main.append(part);
        });
        return stops.length;
      }
      let book,prev,unpaired=null,pageNumber=1;
      const pages=[];
      for(const [i,{c,article}] of list.entries()){
        const id='b'+c.volume+'c'+c.chapter+(short?'n'+i:'');
        const study=!!article.querySelector('.review');
        if(study)article.classList.add('study');
        if(study||!unpaired){
          article.classList.add('start');
          pageNumber++;
          unpaired=study?null:article;
        }else{
          unpaired.classList.add('paired');
          unpaired=null;
        }
        if(c.volume!==book){
          book=c.volume;
          add(header,'div','book',book==='I'?'I   ·   Post-Training Quantization':'II   ·   Quantization-Aware Training and Fine-Tuning');
        }
        if(prev!==id){
          const row=add(header,'a','row');row.href='#'+id;article.id=id;prev=id;
          add(row,'span','',String(short?i+1:c.chapter).padStart(2,'0'));add(row,'span','',short?c.label:c.title);
          add(row,'span','',String(pageNumber));
        }
        const link=article.querySelector('aside a');link.removeAttribute('href');
        const source=article.querySelector('.evidence a');
        if(source)source.textContent='Submission';
        link.textContent='Book '+c.volume+'   /   Ch. '+c.chapter+'   ·   '+c.title;
        main.append(article);
        const length=study?paginate(article,c):1;
        pages.push({title:c.label,page:pageNumber,length});
        pageNumber+=length-1;
      }
      const note=add(header,'p','note',list.length+' cases. We identified the primary goals and secondary checks from the papers. Approximate weight sizes use parameters × bits ÷ 8 in decimal GB before overhead. Highlighting is added. ');
      add(note,'a','','Review archive').href='https://huggingface.co/datasets/nielsr/iclr-2027-reviews/tree/9327bcfeb5c759588e93a604557e80a186d9e612';
      note.append(' · ');
      add(note,'a','','CC BY 4.0').href='https://creativecommons.org/licenses/by/4.0/';
      const limits=[];
      for(const article of main.children){
        const h=article.lastElementChild.getBoundingClientRect().bottom-article.getBoundingClientRect().top;
        if(h>(article.classList.contains('study')?812:397))limits.push([article.innerText.slice(0,90),h]);
      }
      return {count:list.length,expectedPages:pageNumber,pages,oversize:limits,contents:header.offsetHeight};
    },reviewsOnly);
    const {pages,...stats}=report;
    console.log(stats, pages.filter(row=>row.length>1).map(row=>row.length));
    if(report.oversize.length||report.contents>805)throw Error('Check print fit');
    fs.mkdirSync(path.join(out,'pdf'),{recursive:true});
    await page.pdf({path:path.join(out,'pdf',reviewsOnly?'iclr-reviews.pdf':'negative-results.pdf'),preferCSSPageSize:true,printBackground:true,outline:true,tagged:true});
  } finally {await browser.close()}
}
printCases(false).then(()=>printCases(true)).catch(err=>{console.error(err);process.exitCode=1});
