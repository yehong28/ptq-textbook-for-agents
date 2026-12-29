// Both offline readers use the same Markdown subset for the case studies.
function caseGroup(body){
  return body.match(/^\*\*Primary benchmark\*\* · (.+?) · /m)?.[1]||'';
}
function caseTable(block){
  const [head,rule,...rows]=block.split('\n').map(line=>line.split('|').slice(1,-1).map(x=>x.trim()));
  if(!rows.length||rule.length!==head.length||rows.some(row=>row.length!==head.length))throw Error('Invalid comparison table');
  const renderRow=(cells,header)=>'<tr>'+cells.map((cell,i)=>{
    const tag=i===0||header?'th':'td';
    return '<'+tag+(header?' scope="col"':!i?' scope="row"':'')+'>'+inline(cell)+'</'+tag+'>';
  }).join('')+'</tr>';
  return '<div class="comparison"><table><thead>'+renderRow(head,true)+'</thead><tbody>'+
    rows.map(row=>renderRow(row,false)).join('')+'</tbody></table></div>';
}
function caseBody(body){
  const blocks=body.split('\n\n');
  const quoted=blocks.some(p=>p.startsWith('> '));
  const group=caseGroup(body);
  return blocks.map((p,i)=>{
    if(/^\*\*[^*]+\*\*$/.test(p))return '<h4 class="subtopic">'+inline(p.slice(2,-2))+'</h4>';
    if(p.startsWith('| '))return caseTable(p);
    if(group&&i===0)return '<div class="paper-title">'+inline(p)+'</div>';
    const field=p.match(/^\*\*(Primary benchmark|Secondary checks|Model and memory)\*\* · (.*)$/);
    if(field){
      const value=field[2].replace(group+' · ','');
      return '<div class="setting"><b>'+field[1]+'</b><div>'+inline(value)+'</div></div>';
    }
    if(p.startsWith('> ')){
      const [words,byline]=p.slice(2).split('\n>\n> ');
      const highlight=inline(words).replace(/<strong>(.*?)<\/strong>/g,'<mark><strong>$1</strong></mark>');
      return '<blockquote class="review"><div>'+highlight+'</div><cite>'+inline(byline)+'</cite></blockquote>';
    }
    if(p.startsWith('[ICLR 2027 · rejected submission]')){
      return '<div class="evidence">'+inline(p)+'</div>';
    }
    const cls=p.startsWith('**')?'test':i===(group?1:0)&&quoted?'idea':'result';
    return '<p class="'+cls+'">'+inline(p)+'</p>';
  }).join('');
}
