import markdown,re,json,base64
from pathlib import Path as P
s=P("GUIDE.md").read_text()
p=P('../benchmarks/hold_study/RESULTS.md')
if p.exists():
 a=p.read_text().split('## How much')[1].split('[Frame counts]')[0]
 P('appendix/hold_study.md').write_text('# Edge trimming and timing comparisons\n\n## How much'+re.sub(r'\[([^\]]+)\]\([^)]+\)',r'\1',a))
data=json.loads(P('figure_data.json').read_text())
data.update({'17_pipeline':dict(title='How Cross makes predictions',desc='Two independent paths produce 50 sentences and 124 sign labels.',source='hold_text.py, warp_predict.py and warp_cross.py, verified against submission files.'),'18_dtw':dict(title='How a flexible alignment works',desc='Illustrative sequences only. This example contains no measured sample.',source='Schematic of the dynamic programming rule in the frame matcher.')})
idx='# Figure index\n\nUse SVG to edit labels and colors, PDF for vector artwork or PNG for document editors. The first 16 figures use the values in figure_data.json. Run python figures.py with NumPy and Matplotlib installed to redraw all 18. Figures 17 and 18 are diagrams. Sources are relative to the original AIDA workspace, primarily outputs/finals/benchmarks.\n\n'
for k,v in data.items():
 idx+=f"## {k[:2]} / {v['title']}\n\n{v['desc']}\n\nSource — {v['source']}\n\n"+' · '.join(f'[{e.upper()}](figures/{k}.{e})' for e in ('svg','pdf','png'))+'\n\n'
P('FIGURE_INDEX.md').write_text(idx)
def html(t):
 return markdown.markdown(t,extensions=['tables','toc','fenced_code']).replace('<table>','<div class="table"><table>').replace('</table>','</table></div>')
def embed(m):
 k=m[1]; file=P('figures',k+'.svg')
 return 'src="data:image/svg+xml;base64,'+base64.b64encode(file.read_bytes()).decode()+'"'
a=html(s.replace('## 01 /','<details><summary>Browse the 20 sections</summary>\n\n[TOC]\n\n</details>\n\n## 01 /'))
a=re.sub(r'src="figures/(\w+)\.png"',embed,a)
a+='<h2>Experiment tables</h2><p>These are historical snapshots in study order. Earlier selections reflect the evidence available at the time. Scroll horizontally within wide tables.</p>'
for k,n in zip('dec18 translation_lab stream_lab transfer_lab deep_study pose_study review_1628 hold_study warp_study'.split(),['Recognition baselines','Sentence retrieval','Continuous motion','Dictionary transfer and generation','Adaptive timing and density','Camera alignment','Review of 40 exports','Crops, blends and DTW','Trim and Warp training']):
 t=html(P('appendix',k+'.md').read_text())
 a+='<details><summary>'+n+'</summary>'+re.sub(r' id="[^"]+"','',t).replace('h1>','h3>')+'</details>'
assert a.count('data:image')==18
P('Cross.html').write_text('''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>How Cross reached 0.20539 | Team 32 bit</title><style>
*{box-sizing:border-box}html{background:#f0f5f6;color:#19334b;font:17px/1.65 system-ui,sans-serif}body{max-width:950px;margin:auto;background:white;padding:5% 6%;border-top:8px solid #117b73}h1,h2,h3,summary{line-height:1.21;letter-spacing:-.025em}h1{font-size:clamp(2rem,5vw,3.4rem)}h2{padding-top:1.2em;border-top:1px solid #bbd2d6;margin-top:2em;font-size:1.65em}strong{color:#102f46}a,summary{color:#006d69}summary{cursor:pointer;font-weight:650}details{padding:16px;background:#f0f7f7;margin:9px 0;border-radius:6px}img{width:100%;display:block;margin:26px auto}li{margin-bottom:.58em}.table{overflow:auto}table{width:100%;border-collapse:collapse;font-size:.85em;font-variant-numeric:tabular-nums}th,td{padding:9px;text-align:left;vertical-align:top}th{background:#13374e;color:white}tr:nth-child(even){background:#edf5f6}details table{background:white;white-space:nowrap}h2,table,img{break-inside:avoid}nav{font-size:.76rem;letter-spacing:.15em;color:#006d69;font-weight:bold}footer{margin-top:3em} @media print{html{font-size:10pt;background:white}body{padding:0}h2{break-before:page}details,footer{display:none}img{max-height:75mm;object-fit:contain}}
</style><body id="top"><nav>FIELD NOTES &nbsp; / &nbsp; NEPALI SIGN LANGUAGE</nav>'''+a+'<footer><a href="#top">Return to contents ↑</a></footer></body></html>')
