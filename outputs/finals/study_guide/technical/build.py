import re,json,markdown,base64,html
from pathlib import Path as P
from tables import build,table
s=P('study.md').read_text()
for k,t in build().items():s=s.replace('{{'+k+'}}',t)
s=s.replace('The fitted word list is shared in construction across the two branches.', 'We verified its absence in all four fitted vocabularies, each containing 1,780 words.').replace('The final two training seeds are 943 and 287.', 'The seeds are 943 and 287. Full-data fits use 1,583 single-token clips, 1,859 vocabulary entries and 763,025 parameters per neural model.').replace('The final Trim recognition checkpoints have no DTW training penalty.', 'Each Dense model has 472,880 parameters. The final Trim recognition checkpoints have no DTW training penalty.').replace('The clock','The clock')
s=re.sub(r'!\[([^]]+)\]\((\w+)\)',r'![\1](../figures/\2.png)',s)
P('Technical_report.md').write_text(s)
def svg(k):
 return 'data:image/svg+xml;base64,'+base64.b64encode(P('../figures/'+k+'.svg').read_bytes()).decode()
def md(s):
 r=markdown.markdown(s,extensions=['tables','fenced_code'])
 r=re.sub(r'src="../figures/(\w+).png"',lambda m:'src="'+svg(m[1])+'"',r)
 return r.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>').replace('<p>Source ·','<p class="source">Source ·')
parts=s.split('\n## ')[1:]
names=[v.split('\n')[0] for v in parts]
nav=''.join(f'<a href="#s{i}">{name}</a>' for i,name in enumerate(names,1))
header='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>AIDA finals • From landmarks to Cross</title><style>
*{box-sizing:border-box}body{margin:0;background:#eff3f5;color:#172f44;font:17px/1.62 "DejaVu Sans","Noto Sans Devanagari",sans-serif}main{margin:0 auto;max-width:1050px}article,header,section{background:white;padding:4.8% 6%;margin:20px 0;border-top:4px solid #15766c}header{background:#122f44;color:white}h1{font-size:2.35em;letter-spacing:-.04em;line-height:1.15}h2{font-size:1.7em;line-height:1.18;letter-spacing:-.035em;margin:.45em 0 .9em}h3{line-height:1.28}small,.source{color:#156d68;font-size:.78em}small{font-weight:bold;letter-spacing:.09em}header small,header a{color:#8ee2ce}nav{display:grid;grid-template-columns:1fr 1fr;gap:.25em 1em}nav a{font-size:.81em;color:#d4ecec;text-decoration:none}a,summary{color:#086a68}a:hover{text-decoration:underline}div.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;font-size:.84em;line-height:1.42;font-variant-numeric:tabular-nums}td,th{padding:.54em .6em;vertical-align:top;text-align:left}th{background:#173951;color:white}tr:nth-child(even){background:#edf5f5}td{border-bottom:1px solid #dde7e9}blockquote{background:#e5f5ef;border-left:4px solid #168479;margin:1em 0;padding:.1em 1em}img{display:block;width:100%;max-height:410px;object-fit:contain}footer{font-size:.78em;display:flex;justify-content:space-between;gap:1em;margin-top:1.5em}details{margin:.6em 0;padding:.75em;border:1px solid #c9dcdc;background:white}summary{cursor:pointer;font-weight:bold}details table{white-space:nowrap}details h1,details h2{font-size:1.2em}section{font-size:.9em}section input{box-sizing:border-box;width:100%;font:inherit;padding:12px;border:1px solid teal}button{padding:9px 14px;border:0;background:#115454;color:white;font:inherit;cursor:pointer;margin:.5em .4em .5em 0}section img{max-height:none}details a{overflow-wrap:anywhere}#tools{background:#fff;position:sticky;top:0;z-index:5;padding:8px;border-bottom:1px solid #aad1c9}.source{overflow-wrap:anywhere}
@media(max-width:720px){nav{display:block}nav a{display:block;margin-bottom:.45em}body{font-size:16px}table{min-width:570px}#tools{position:static}}
@page{size:A4;margin:15mm 15mm 14mm}
@media print{body{font-size:11.1pt;line-height:1.48;background:white;print-color-adjust:exact;-webkit-print-color-adjust:exact}header,article{padding:4mm 0 0;margin:0;break-before:page}header{break-before:auto;color:#162f45;background:white}header a,header small{color:#146969}nav{display:block;columns:1}nav a{display:block;font-size:9.4pt;line-height:1.64;color:#193850}section,footer,.noprint{display:none}p{margin:.82em 0}h2{font-size:18.2pt;margin:.38em 0 .65em}h1{font-size:28pt;margin:.45em 0}.scroll{overflow:visible!important}td,th{padding:.42em .52em}table{font-size:9.1pt}article img{max-height:55mm}#s24 table,#s25 table{font-size:8.75pt}#s24 td,#s25 td{padding:.32em .5em}article.dense{font-size:10.5pt}article.dense table{font-size:9.2pt}article.dense img{max-height:48mm}#s1 img,#s12 img,#s28 img{max-height:43mm}#s24,#s25{font-size:10pt}.source{font-size:8pt}tr{break-inside:avoid}}
</style><body><main><header id="top"><small>TEAM 32 BIT &nbsp; / &nbsp; AIDA FINALS &nbsp; / &nbsp; 19 DEC 2026</small><h1>From landmarks to Cross</h1><p>Technical study of Nepali Sign Language translation and isolated-sign recognition. Five-fold combined score <b>0.20355</b> · Reported public score <b>0.20539</b></p><p class="noprint"><a href="#archive">Search experiment tables</a> &nbsp; · &nbsp; <a href="#figures">Browse 18 figures</a></p><nav>'''+nav+'</nav></header>'
out=header
for i,s in enumerate(parts,1):
 title,body=s.split('\n',1)
 group=next(g for z,g in [(4,'Data and evaluation'),(10,'Preprocessing'),(12,'Baselines'),(18,'Translation'),(23,'Recognition'),(28,'Inference and validation'),(30,'Defense and audit')] if i<=z)
 den='dense' if i in [1,3,9,10,12,13,14,17,18,19,21,22,24,25,26,27,28] else ''
 out+=f'<article class="{den}" id="s{i}"><small>{group.upper()} &nbsp; / &nbsp; TEAM 32 BIT</small><h2>{title}</h2>'+md(body)+f'<footer><a href="#top">Contents ↑</a><a href="#archive">Experiment tables</a><a href="#s{i+1 if i<30 else 1}">Next chapter →</a></footer></article>'
archive=[]
def add(title,text):
 txt=re.sub(r'!\[[^]]*\]\([^)]+\)','',text)
 txt=re.sub(r'\[([^]]+)\]\((?!http)[^)]+\)',r'\1',txt)
 archive.append('<details><summary>'+html.escape(title)+'</summary>'+md(txt)+'</details>')
rows=[]
def scan(path,z,key=[]):
 if not isinstance(z,dict):return
 for k,v in z.items():
  if isinstance(v,dict):scan(path,v,key+[k])
  elif type(v) in [float,int]:rows.append([path,' / '.join(key),k,v])
for root in ['experiments','motion_match','alignment','translation_audit','translation_comparison','fewshot','offline_bilstm','overnight']:
 for f in sorted(P('../..',root).glob('*/track*/selection.json' if root=='overnight' else '*.json')):
  scan(str(f.relative_to('../..')),json.loads(f.read_text()))
add('Early runs · Exact scores, diagnostics and epoch choices',table(['Record','Group','Field','Value'],rows))
for letter,name in zip('ABCDEFGHI','dec18 translation_lab stream_lab transfer_lab deep_study pose_study review_1628 hold_study warp_study'.split()):
 base=P('../../benchmarks',name)
 add(letter+' · '+name+' / results',P('../appendix',name+'.md').read_text())
 for file in sorted(base.glob('*.md')):
  if file.name in ['comparison.md','comparison_initial.md','RESULTS.md','spelling_plan.md'] or 'protocol' in file.name.lower():continue
  add(letter+' · '+name+' / '+file.stem,file.read_text())
add('J · Additional matched controls / individual folds',table(['Method','F0','F1','F2','F3','F4','Mean'],[[k,*v,sum(v)/5] for k,v in json.loads(P('ablation.json').read_text()).items()]))
q=json.loads(P('../appendix/cross_components.json').read_text())
add('K · Cross / official metric components',table(['Condition','Fold','BLEU','ROUGE','chrF++','T1','Accuracy','Macro F1','T2','Combined'],[[k,f,*[z[x] for x in ('t1_bleu4','t1_rouge_l','t1_chrf++','t1','t2_accuracy','t2_macro_f1','t2','final')]] for k,w in q.items() for f,z in w.items()]))
out+='''<section id="archive"><h2>Experiment archive</h2><p>Search a row by name, for example “tuples”, “bilstm”, “trim_dtw” or “oracle”. A–I preserve the original study tables. Historical recommendations refer to the stage at which they were written. Metrics, sample sizes and eligibility differ by table. Repeated records are comparisons, not independent fits. Early runs list numeric fields individually.</p><div id="tools"><input type="search" id="q" aria-label="Filter experiment rows" placeholder="Search table rows"><button onclick="expandAll(true)">Open all</button><button onclick="expandAll(false)">Collapse all</button><a href="#top">Contents ↑</a> &nbsp; <span id="count"></span></div>''' + ''.join(archive)+'</section><section id="figures"><h2>Figures and sources</h2>'
for f in sorted(P('../figures').glob('*.svg')):
 out+=f'<details><summary>{f.stem.replace("_"," ")}</summary><img alt="{f.stem}" src="{svg(f.stem)}"></details>'
out+='''<a href="#top">Contents ↑</a></section></main><script>
const ds=Array.from(document.querySelectorAll('#archive details')),q=document.querySelector('#q');
function expandAll(b){ds.forEach(d=>d.open=b)}
function filter(){const x=q.value.toLowerCase().trim();let n=0;ds.forEach(d=>{let c=0;d.querySelectorAll('table').forEach(t=>{let a=0;t.querySelectorAll('tbody tr').forEach(r=>{const hit=r.textContent.toLowerCase().includes(x);r.hidden=!hit;if(hit)a++});t.parentNode.hidden=!a;c+=a});d.hidden=!!x&&!c;d.open=!!x&&c>0;n+=c});document.querySelector('#count').textContent=n+' rows'}
q.addEventListener('input',filter);filter()</script></body></html>'''
P('Cross_technical.html').write_text(out)
print(len(parts),len(archive),out.count('<table>'),len(rows),len(out))
