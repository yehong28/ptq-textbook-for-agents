"""Build the offline reasoning-cost explorer. Standard library, no network."""
import csv
import json
import html
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(kind, size):
    with (HERE / f"{kind}_thresholds.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == size
    keep = "model method bits task prompts bf16_correct quant_correct bf16_tokens quant_tokens".split()
    return [{k:html.escape(r[k]) if k in ("model", "method", "task") else int(r[k])
             for k in keep if k in r} for r in rows]


PAGE = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'">
<title>Reasoning cost · PTQ Research Library</title>
<style>
:root{--ink:#112d30;--teal:#00695f;--muted:#4a6566;--line:#d4dfdb;--paper:#f6f8f6;--warm:#96551d}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.5 "Segoe UI",Arial,sans-serif;font-variant-numeric:tabular-nums}
header{background:var(--ink);color:white}header div,main{width:min(1210px,93%);margin:auto}header div{padding:15px 0;display:flex;align-items:center;justify-content:space-between;gap:16px}
header strong{display:flex;align-items:center;gap:11px;font-size:18px}svg{color:#70d8bc}header a{color:#dcf7ee}main{padding:28px 0 50px}h1,h2,p{margin:0}h1{font-size:clamp(26px,3.3vw,40px);line-height:1.18;letter-spacing:-1.1px;margin:5px 0 8px}
h2{font-size:19px;letter-spacing:-.3px}p,small{color:var(--muted)}a{color:var(--teal);text-underline-offset:3px}
button,input,select{font:inherit;color:inherit;accent-color:var(--teal);cursor:pointer}button,select{padding:7px 12px;background:white;border:1px solid #b6cac4;border-radius:6px}button:hover{background:#e5f3ef}
:focus-visible{outline:3px solid #b46315;outline-offset:3px}.eyebrow,label,th{color:var(--muted);font-size:12px;font-weight:650;letter-spacing:.4px}.eyebrow{text-transform:uppercase;color:var(--teal);letter-spacing:1.4px}
.controls,.stats{display:grid;gap:14px;margin:20px 0}.controls{grid-template-columns:1fr 1fr}.control,.stats>div,.card,details{background:white;border:1px solid var(--line);border-radius:10px}
.control{padding:16px 20px}.control label{display:flex;justify-content:space-between;align-items:center;font-size:14px;color:var(--ink);letter-spacing:0}.control output{font-weight:700;font-size:22px;color:var(--teal)}
input[type=range]{width:100%;margin:12px 0 6px}.stats{grid-template-columns:repeat(4,1fr)}.stats>div{padding:12px 17px}.stats b{font-size:28px;display:block;line-height:1.3}
.good{color:var(--teal)}.bad{color:var(--warm)}.stats small{font-size:14px}.filters,.line{display:flex;align-items:center;justify-content:space-between;gap:10px;flex-wrap:wrap}.filters{justify-content:flex-start;padding:14px 0}.filters label{display:grid;gap:3px}.filters select{font-size:14px;font-weight:400}#reset{align-self:end;margin-left:auto}
.card{overflow:hidden}.heading{padding:18px 20px 0}.scroll{overflow:auto;max-height:590px}table{border-collapse:separate;border-spacing:0;width:100%;white-space:nowrap;text-align:right;font-size:14px}th,td{padding:11px 14px;border-bottom:1px solid #e3ebe8}
th{background:#eef3f1;position:sticky;top:0;z-index:1}td:first-child,th:first-child,td:last-child,th:last-child{text-align:left}td small{display:block}tr:hover{background:#f5faf8}
.track{display:inline-block;position:relative;height:10px;width:112px;border-radius:3px;background:#e7edeb;margin-right:10px;vertical-align:middle}
.track:after{content:"";position:absolute;left:50%;top:-3px;height:16px;border-left:1px solid #546967}.bar{display:block;position:absolute;height:10px;border-radius:2px}.ratio{display:inline-block;width:66px;font-weight:650}
.pill{display:inline-block;padding:3px 8px;border-radius:5px;font-size:12px;font-weight:600;background:#e2f3ec}.pill.bad{background:#fbecdb}.pill.warn{background:#ffdeba;color:#783f0a}
details{padding:16px 20px;margin-top:16px}summary{font-weight:650;cursor:pointer}details p{margin:10px 0}.foot{padding:13px 18px;font-size:13px}
@media(max-width:720px){.controls{grid-template-columns:1fr}.stats{grid-template-columns:repeat(2,1fr)}.stats,.controls{gap:8px}.filters label{flex:1 1 42%}.control{padding:12px}header strong{font-size:15px}main{padding-top:20px}.stats small{font-size:12px}}
</style></head>
<body><header><div><strong><svg width="26" height="26" viewBox="0 0 26 26" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true"><path d="M3 3h7v20H3zM12 3h5v20h-5zm8 1 4 18"/></svg>PTQ Research Library</strong><a href="../../research_notes/discovery/reasoning-cost.md">Source note ↗</a></div></header>
<main><div class="eyebrow">Reasoning only · Hypothetical rates</div>
<h1>When does faster decoding pay off?</h1>
<p>Compare reasoning time per correct answer with BF16. The model uses reported task averages and your assumptions. No serving speeds were measured here.</p>
<section class="controls">
<div class="control"><label for="rate">Quantized decode rate vs BF16 <output id="rateText"></output></label><input id="rate" type="range" min="0.5" max="8" step="0.05" value="1.5"><small>0.5× to 8× · Same assumed rate ratio for every row</small></div>
<div class="control"><label for="fee">Shared overhead per request <output id="feeText"></output></label><input id="fee" type="range" min="0" max="10000" step="100" value="0"><small>Fixed time in equivalent BF16 tokens, added to both paths</small></div>
</section>
<section class="card"><div class="heading"><div class="line"><h2>Scenario comparison</h2><small id="nrows"></small><label>Outcome <select id="outcome"><option value="any">All outcomes</option><option value="gap">Faster yet costlier</option><option value="cheap">Cheaper per correct</option><option value="dear">Costlier per correct</option><option value="impossible">Unreachable parity</option></select></label></div>
<div class="filters">
<label>View<select id="view"><option value="task">Individual tasks</option><option value="panel">Six-task panels</option></select></label>
<label>Model<select id="model"></select></label><label>Method<select id="method"></select></label>
<label>Bits<select id="bits"></select></label><label>Benchmark<select id="task"></select></label>
<label>Order<select id="sort"><option value="high">Highest cost first</option><option value="low">Lowest cost first</option><option value="gap">Faster yet costlier first</option><option value="acc">Biggest accuracy loss</option></select></label>
<button id="reset">Reset</button></div></div></section>
<div class="stats" aria-live="polite" id="stats"></div>
<section class="card"><div class="scroll" tabindex="0" aria-label="Scrollable comparison table">
<table><thead><tr><th>Model / task</th><th>Method</th><th>Correct<br>BF16 → quant.</th><th>Accuracy Δ</th><th>Modeled time<br>vs BF16</th><th>Rate needed<br>per correct</th><th>Time per correct vs BF16</th><th>Outcome</th></tr></thead><tbody id="rows"></tbody></table>
</div><p class="foot">Counts reflect all active filters. Center line = BF16 parity (1×). Bar length uses a log scale from 0.25× to 4× and stops at the edges. Numbers show the full ratio. Lower is better.</p></section>
<details><summary>How to read the thresholds</summary>
<p>Let B and Q be total reasoning tokens, b and q the numbers correct, r the assumed rate ratio and H the shared overhead per request multiplied by the number of prompts. Time uses one BF16 token as its unit.</p>
<p><b>Total time ratio</b> = (Q/r + H) / (B + H). <b>Time per correct ratio</b> = total time ratio × b/q. Incorrect attempts count toward the time spent. The needed rate is Q / [(q/b)(B + H) − H]. If the denominator is nonpositive, no finite rate can reach parity.</p>
<p>Each panel pools all 530 questions across six tasks using totals. AIME25 contributes 30 questions and the other five contribute 100 each. Task rows reuse BF16 references across methods and are not independent trials. Counts are reconstructed from rounded accuracy percentages and printed mean reasoning lengths.</p>
<p>These estimates omit final answer generation, actual prefill times, queueing, hardware utilization and differences in serving overhead. A faster yet costlier row finishes all attempts sooner but uses more time per correct answer.</p>
<p><a href="../../research_notes/discovery/reasoning-cost.md">Source note</a> · <a href="task_thresholds.csv">Task data</a> · <a href="panel_thresholds.csv">Panel data</a> · <a href="break_even.py">Calculations</a></p></details></main>
<script>
const data=__DATA__;
const el=id=>document.getElementById(id), dims=['model','method','bits','task'];
function calc(d,r,f){
 const h=d.prompts*f, b=d.bf16_correct, q=d.quant_correct, t=(d.quant_tokens/r+h)/(d.bf16_tokens+h);
 const rem=q*(d.bf16_tokens+h)-b*h, cost=t*b/q;
 return {...d,t,cost,required:rem>0?d.quant_tokens*b/rem:Infinity,acc:100*(q-b)/d.prompts,
 faster:t<1-1e-10,cheaper:cost<1-1e-10,dearer:cost>1+1e-10};
}
const num=x=>x.toLocaleString('en-US'), fmt=x=>x.toFixed(Math.abs(x-1)<0.005&&Math.abs(x-1)>1e-10?4:2)+'×';
function row(d){
 const pos=Math.min(50,Math.max(-50,Math.log2(d.cost)*25)), tint=d.dearer?'bad':'good';
 const label=d.dearer?(d.faster?'Faster yet costlier':'Costlier'):d.cheaper?'Cheaper':'At parity';
 return '<tr><td><b>'+d.model+'</b><small>'+(d.task||'All six tasks')+' · n = '+d.prompts+'</small></td><td>'+d.method+' · W'+d.bits+'</td><td>'+d.bf16_correct+' → '+d.quant_correct+'</td><td>'+(d.acc>0?'+':'')+d.acc.toFixed(1)+' pp</td><td>'+fmt(d.t)+'</td><td>'+(isFinite(d.required)?fmt(d.required):'Unreachable')+'</td><td><span class="track"><i class="bar" style="background:var(--'+(d.dearer?'warm':'teal')+');left:'+(50+Math.min(pos,0))+'%;width:'+Math.abs(pos)+'%"></i></span><span class="ratio '+tint+'">'+fmt(d.cost)+'</span></td><td><span class="pill '+(d.dearer&&d.faster?'warn':tint)+'">'+label+'</span></td></tr>';
}
function draw(){
 const r=+el('rate').value,f=+el('fee').value,panel=el('view').value==='panel';
 el('rateText').textContent=fmt(r);el('feeText').textContent=num(f);el('task').disabled=panel;if(panel)el('task').value='';
 const gap=d=>d.faster&&d.dearer;
 const match={any:()=>true,gap,cheap:d=>d.cheaper,dear:d=>d.dearer,impossible:d=>!isFinite(d.required)}[el('outcome').value];
 const list=data[el('view').value].filter(d=>dims.every(k=>(k==='task'&&panel)||!el(k).value||String(d[k])===el(k).value)).map(d=>calc(d,r,f)).filter(match);
 const count=fn=>list.filter(fn).length;
 const metrics=[['Faster overall',count(d=>d.faster),''],['Cheaper per correct',count(d=>d.cheaper),'good'],['Costlier per correct',count(d=>d.dearer),'bad'],['Faster yet costlier',count(gap),'bad']];
 el('stats').innerHTML=metrics.map(([label,n,c])=>'<div><small>'+label+'</small><b class="'+c+'">'+n+'</b></div>').join('');
 el('nrows').textContent=list.length+' of '+data[el('view').value].length+(panel?' panels':' task comparisons');
 const order=el('sort').value;
 list.sort((a,b)=>order==='acc'?a.acc-b.acc:order==='gap'?Number(gap(b))-Number(gap(a))||b.cost-a.cost:order==='low'?a.cost-b.cost:b.cost-a.cost);
 el('rows').innerHTML=list.map(row).join('')||'<tr><td colspan="8">No matching comparisons. Change the filters or reset.</td></tr>';
}
for(const k of dims){
 el(k).add(new Option('All',''));
 for(const v of [...new Set(data.task.map(d=>d[k]))].sort())el(k).add(new Option(v,v));
}
document.querySelectorAll('input,select').forEach(x=>x.addEventListener('input',draw));
el('reset').onclick=()=>{for(const x of document.querySelectorAll('select'))x.selectedIndex=0;el('rate').value='1.5';el('fee').value='0';draw()};
draw();
</script></body></html>'''


if __name__ == "__main__":
    data = {"task": read("task", 96), "panel": read("panel", 16)}
    for panel in data["panel"]:
        tasks = [t for t in data["task"] if all(t[k] == panel[k] for k in ("model", "method", "bits"))]
        assert len(tasks) == len({t["task"] for t in tasks}) == 6
        for key in ("prompts", "bf16_tokens", "quant_tokens", "bf16_correct", "quant_correct"):
            assert sum(t[key] for t in tasks) == panel[key] and all(t[key] > 0 for t in tasks)
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    dest = HERE / "explorer.html"
    dest.write_text(PAGE.replace("__DATA__", payload), encoding="utf-8")
    print(dest)
