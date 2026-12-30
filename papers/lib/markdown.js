"use strict";
// Small Markdown reader. Text is escaped; math goes through KaTeX as MathML, so no fonts or stylesheet are needed.
function mdRender(src){
  const store=[]; const hold=h=>{store.push(h);return "\uE000"+(store.length-1)+"\uE001"};
  const esc=t=>t.replace(/&(?!#?\w+;)/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
  const fix=t=>t.replace(/\\mbox\b/g,"\\text").replace(/\\(text|mathrm|operatorname|texttt|textbf|textit)\{([^{}$]*)\}/g,(m,a,b)=>"\\"+a+"{"+b.replace(/(^|[^\\])_/g,a==="mathrm"||a==="operatorname"?"$1_":"$1\\_")+"}").replace(/\\(trace|tr)\b(?=\s*[{(\\])/g,"\\operatorname{tr}").replace(/\\([Bb]igg?[lr]?)\{(\\[a-zA-Z]+)\}/g,"\\$1$2");
  const tex=(t,d)=>{t=fix(t);try{return katex.renderToString(t.trim(),{displayMode:d,output:"mathml",throwOnError:true,strict:false,trust:false})}
    catch(e){return (d?"<pre class=badmath>":"<code class=badmath>")+esc(t)+(d?"</pre>":"</code>")}};
  function inline(t){
    t=t.replace(/(`+)([\s\S]*?[^`])\1(?!`)/g,(m,a,c)=>hold("<code>"+c.trim().replace(/&/g,"&amp;").replace(/</g,"&lt;")+"</code>"));
    t=t.replace(/\\\$/g,()=>hold("$"));
    t=t.replace(/\$\$([\s\S]+?)\$\$/g,(m,c)=>hold(tex(c,true))).replace(/\\\[([\s\S]+?)\\\]/g,(m,c)=>hold(tex(c,true)))
       .replace(/\\\(([\s\S]+?)\\\)/g,(m,c)=>hold(tex(c,false)))
       .replace(/\$(?!\s)((?:\\.|[^$\\])+?)(?<!\s)\$(?!\d)/g,(m,c)=>hold(tex(c,false)));
    t=t.replace(/<br\s*\/?>/gi,()=>hold("<br>")).replace(/<(\/?)(sub|sup)>/gi,(m,a,b)=>hold("<"+a+b.toLowerCase()+">"));
    t=t.replace(/<(https?:\/\/[^\s>]+)>/g,(m,u)=>hold('<a href="'+esc(u)+'">'+esc(u)+"</a>"));
    t=t.replace(/\\([\\`*_{}\[\]()#+\-.!|<>~])/g,(m,c)=>hold(esc(c)));
    t=esc(t);
    t=t.replace(/!?\[((?:[^\[\]]|\[[^\[\]]*\])*)\]\(\s*((?:[^()\s]|\([^()\s]*\))+)(?:\s+&quot;[^)]*)?\s*\)/g,(m,a,u)=>/^https?:\/\//.test(u)?hold('<a href="'+u+'">')+a+hold("</a>"):a);
    t=t.replace(/\*\*(\S|\S[\s\S]*?\S)\*\*(?!\*)/g,"<strong>$1</strong>").replace(/(^|[^\w*])\*(?=[^\s*])([^*]*?[^\s*])\*(?!\w)/g,"$1<em>$2</em>")
       .replace(/(^|[^\w])__(?=\S)([^_]+?)__(?!\w)/g,"$1<strong>$2</strong>").replace(/(^|[^\w])_(?=[^\s_])([^_]*?[^\s_])_(?!\w)/g,"$1<em>$2</em>");
    t=t.replace(/(^|[\s(])(https?:\/\/[^\s<)]+[^\s<).,;:])/g,'$1<a href="$2">$2</a>');
    return t;
  }
  function cells(l){
    l=l.trim(); if(l[0]==="|")l=l.slice(1); const out=[];let cur="",tick=false,dol=false;
    for(let i=0;i<l.length;i++){const c=l[i];
      if(c==="\\"&&i+1<l.length){cur+=(l[i+1]==="|"&&!dol?"|":c+l[i+1]);i++;continue}
      if(c==="`")tick=!tick; else if(c==="$"&&!tick&&(dol||l.indexOf("$",i+1)>0))dol=!dol;
      if(c==="|"&&!tick&&!dol){out.push(cur);cur=""}else cur+=c}
    if(cur.trim())out.push(cur); return out;
  }
  const isSep=l=>l!==undefined&&/^\s*\|?\s*:?-+:?\s*(\|\s*:?-+:?\s*)*\|?\s*$/.test(l)&&l.includes("-")&&l.includes("|");
  const LI=/^(\s*)([-*+]|\d{1,4}[.)])\s+(.*)$/;
  function blocks(L){
    let h="",i=0;
    while(i<L.length){
      const l=L[i]; let m;
      if(!l.trim()){i++;continue}
      if(m=l.match(/^\s*(`{3,}|~{3,})/)){const f=m[1],b=[];i++;while(i<L.length&&!L[i].trim().startsWith(f))b.push(L[i++]);i++;h+=hold("<pre><code>"+b.join("\n").replace(/&/g,"&amp;").replace(/</g,"&lt;")+"</code></pre>");continue}
      if(m=l.match(/^(#{1,6})\s+(.*?)\s*#*$/)){const n=m[1].length;h+="<h"+n+">"+inline(m[2])+"</h"+n+">";i++;continue}
      if(/^\s*([-*_])(\s*\1){2,}\s*$/.test(l)){h+="<hr>";i++;continue}
      if(/^\s*>/.test(l)){const b=[];while(i<L.length&&/^\s*>/.test(L[i]))b.push(L[i++].replace(/^\s*>\s?/,""));h+="<blockquote>"+blocks(b)+"</blockquote>";continue}
      if(m=l.match(/^\s*(\$\$|\\\[)/)){const c=m[1]==="$$"?"$$":"\\]";const b=[l.trim().slice(2)];if(!b[0].includes(c)){i++;while(i<L.length&&!L[i].includes(c))b.push(L[i++]);if(i<L.length)b.push(L[i])}i++;
        const t=b.join("\n"),k=t.lastIndexOf(c);h+='<div class="eq">'+hold(tex(k<0?t:t.slice(0,k),true))+"</div>"+(k>=0&&t.slice(k+2).trim()?"<p>"+inline(t.slice(k+2))+"</p>":"");continue}
      if(l.includes("|")&&isSep(L[i+1])){const H=cells(l),al=cells(L[i+1]).map(c=>/:\s*$/.test(c)?(/^\s*:/.test(c)?"center":"right"):"left");i+=2;
        h+='<div class="scroll"><table><thead><tr>'+H.map((c,j)=>'<th class="'+al[j]+'">'+inline(c.trim())+"</th>").join("")+"</tr></thead><tbody>";
        while(i<L.length&&L[i].trim()&&L[i].includes("|")){h+="<tr>"+cells(L[i++]).map((c,j)=>'<td class="'+(al[j]||"left")+'">'+inline(c.trim())+"</td>").join("")+"</tr>"}
        h+="</tbody></table></div>";continue}
      if(m=l.match(LI)){const base=m[1].length,ord=/\d/.test(m[2]),st=parseInt(m[2]);let it="";
        while(i<L.length&&(m=L[i].match(LI))&&m[1].length<=base+1&&/\d/.test(m[2])===ord){
          const ind=L[i].length-m[3].length,b=[m[3]];i++;
          while(i<L.length){const n=L[i];if(!n.trim()){const x=L[i+1];if(x!==undefined&&/^\s/.test(x)&&x.search(/\S/)>base+1){b.push("");i++;continue}break}
            const s=n.search(/\S/); if(s>base+1){b.push(n.slice(Math.min(s,ind)));i++}else if(LI.test(n)||/^\s*(#{1,6}\s|>|`{3}|~{3}|\$\$|\|)/.test(n)||!b[b.length-1])break;else{b.push(n);i++}}
          let x=blocks(b); const p=x.match(/^<p>([\s\S]*?)<\/p>/); if(p)x=p[1]+x.slice(p[0].length); it+="<li>"+x+"</li>";
          let j=i;while(j<L.length&&!L[j].trim())j++; const n=j<L.length&&L[j].match(LI); if(n&&n[1].length<=base+1&&n[1].length>=base&&/\d/.test(n[2])===ord)i=j;
        }
        h+=ord?'<ol start="'+st+'">'+it+"</ol>":"<ul>"+it+"</ul>";continue}
      const b=[l];i++;
      while(i<L.length&&L[i].trim()&&!/^\s*(#{1,6}\s|>|`{3}|~{3}|\$\$\s*$|\\\[)/.test(L[i])&&!LI.test(L[i])&&!(L[i].includes("|")&&isSep(L[i+1])))b.push(L[i++]);
      h+="<p>"+inline(b.join("\n"))+"</p>";
    }
    return h;
  }
  let h=blocks(src.replace(/\r/g,"").replace(/\t/g,"    ").split("\n"));
  while(/\uE000/.test(h))h=h.replace(/\uE000(\d+)\uE001/g,(m,n)=>store[+n]);
  return h;
}
if(typeof module!=="undefined")module.exports=mdRender;
