// Validate the readers against the canonical acceptance roster and every published ID.
const {chromium}=require('playwright'),path=require('node:path'),fs=require('node:fs'),assert=require('node:assert/strict');
const source=__dirname,dir=path.resolve(source,'../../../output');
const url=f=>require('node:url').pathToFileURL(path.join(dir,f+'.html')).href;
const all=new Set(Array.from({length:469},(_,i)=>'Q'+String(i).padStart(3,'0')));
(async()=>{
 const b=await chromium.launch({channel:'chrome',headless:true,args:['--disable-background-networking','--disable-sync']});
 try{
  let errs=[];
  const p=await b.newPage({viewport:{width:1300,height:880}});
  p.on('pageerror',e=>errs.push(e.message));
  const width=async()=>assert.ok(await p.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
  for(const [name,num] of [['post-training',128],['qat-finetuning',37]]){
   await p.goto(url(name));await width();
   await p.locator('[data-v="studies"]').click();
   await p.locator('.study').first().waitFor();await width();
   assert.equal(await p.locator('.study article').count(),num);
   assert.equal(await p.locator('.study .experiment').count(),num);
   await p.locator('#section').selectOption('1');
   await p.waitForFunction(()=>location.hash==='#studies/1');
   const count=await p.locator('.study').count();
   assert.ok(count>0&&count<num);
   await p.locator('[data-v="contents"]').click();
   await p.locator('.grid').first().waitFor();
   await p.locator('[href="#chapter/1"]').first().click();
   await p.locator('.study').first().waitFor();
   assert.equal(await p.locator('.study').count(),count);
   await p.setViewportSize({width:382,height:790});await width();
   await p.setViewportSize({width:1300,height:880});
   console.log('Chapters verified',name,num);
  }
  for(const name of ['main-conference']){
   const expected=all,refs=264;
   await p.goto(url(name));await width();
   assert.equal(await p.locator('article').count(),expected.size);
   let check=await p.evaluate(()=>{
    const select=e=>[...document.querySelectorAll(e)];
    const bad=select('article').filter(a=>['.method p+p','.experiment p','.reported p','.interpretation p','h4','.author'].some(x=>!a.querySelector(x)?.textContent.trim())).map(x=>x.id);
    let count=0;
    for(const anchor of select('a[href^="#"]')){if(!document.getElementById(anchor.getAttribute('href').slice(1)))bad.push(anchor.getAttribute('href'));count++}
    return {ids:select('article').map(a=>a.id.slice(6)),count,bad,local:select('a[href^="../data"]').map(x=>x.getAttribute('href'))};
   });
   assert.deepEqual(check.bad,[]);assert.deepEqual(new Set(check.ids),expected);
   for(const f of check.local)assert.ok(fs.existsSync(path.resolve(dir,f.split('#')[0])),f);
   assert.equal(await p.locator('#count').textContent(),expected.size+' papers');
   await p.selectOption('#venue','ICML');assert.equal(await p.locator('article:not([hidden])').count(),refs);
   await p.selectOption('#scope','pt');assert.equal(await p.locator('article:not([hidden])').count(),111);
   await p.locator('#reset').click();
   await p.fill('#q','#116');assert.equal(await p.locator('article:not([hidden])').count(),1);
   await p.uncheck('#opinion');assert.ok(!await p.locator('#paper-Q116 .interpretation').isVisible());
   await p.check('#opinion');
   await p.locator('#reset').click();
   const anchor='Q000';
   await p.goto(url(name)+'#paper-'+anchor);
   await p.waitForFunction(a=>Math.abs(document.querySelector('#paper-'+a).getBoundingClientRect().top)<5,anchor);
   await p.setViewportSize({width:385,height:790});await width();
   await p.locator('#top').scrollIntoViewIfNeeded();
   await p.locator('#menu').click();assert.ok(await p.locator('#toc').isVisible());
   await p.locator('#toc a[href="#p3"]').click();
   await p.waitForFunction(()=>location.hash==='#p3');
   await p.setViewportSize({width:1300,height:880});
   console.log('Reader verified',name,expected.size,'articles,',check.count,'internal links,',check.local.length,'library files');
  }
  assert.deepEqual(errs,[]);
 }finally{await b.close()}
})().catch(e=>{console.error(e);process.exitCode=1})
