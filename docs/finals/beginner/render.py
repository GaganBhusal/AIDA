from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor as C
from reportlab.platypus import Paragraph,Image
from pathlib import Path
from html import escape
import re,subprocess,tempfile
from functools import lru_cache
for key,style in [('D',''),('DB','-Bold')]:
 fm.registerFont(TTFont(key,'/usr/share/fonts/truetype/dejavu/DejaVuSans'+style+'.ttf'))
fm.registerFontFamily('D',normal='D',bold='DB')
c=canvas.Canvas('Start_here.pdf',pagesize=(595,842))
c.setTitle('How our sign language system works • Team 32 bit')
navy='#162F46';teal='#086C64';light='#E6F4F1'
def label(x,y,t,sz=10,b=0,col=navy):
 c.setFillColor(C(col));c.setFont('DB' if b else 'D',sz);c.drawString(x,y,t)
def p(t,z,b=False):
 return Paragraph(re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',escape(t)),ParagraphStyle('b',fontName='DB' if b else 'D',fontSize=z,leading=z*1.4,textColor=C(navy)))
d=tempfile.TemporaryDirectory()
@lru_cache(None)
def card(t):
 lines=t.replace('> ','').splitlines()
 path=d.name+'/'+str(len(list(Path(d.name).glob('*'))))+'.png'
 markup='<b>'+escape(lines[0])+'</b>\n'+'\n'.join(escape(x) for x in lines[1:])
 subprocess.run(['pango-view','-q','--font=DejaVu Sans 12','--dpi=216','--width=466','--markup','--margin=0','--spacing=5','--background='+light,'--foreground='+teal,'--text='+markup,'-o',path],check=True)
 q=Image(path);q.drawWidth=q.imageWidth/3;q.drawHeight=q.imageHeight/3
 return q
s=Path('Start_here.md').read_text().split('\n## ')[1:]
def items(txt,z):
 for v in txt.strip().split('\n\n'):
  special=v.startswith('>')
  q=card(v) if special else p(v,z)
  w,h=q.wrap(503,900)
  yield q,h+(24 if special else 0),special
h='''<!DOCTYPE html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>How our sign language system works</title><style>body{background:#fafbf9;margin:36px auto;max-width:720px;padding:0 5%;color:#162f46;font:19px/1.65 system-ui,sans-serif}h1,h2{line-height:1.2}aside{background:#e6f4f1;color:#07554f;padding:18px;border-left:4px solid #086c64;border-radius:4px;line-height:1.85}strong{color:#0a605a}article{margin:3em 0;border-top:1px solid #97beb8;padding-top:1.5em}a,summary,small{color:#086c64;cursor:pointer}summary{font-weight:bold}small{font-weight:bold;font-size:14px;letter-spacing:1.2px}article a{font-size:15px}details li{margin-bottom:5px}</style><body id="top"><small>TEAM 32 BIT &nbsp; / &nbsp; AIDA FINALS</small><h1>How our sign language system works</h1><details><summary>Choose a question</summary><ol>'''
h+=''.join(f'<li><a href="#p{i}">{t.splitlines()[0]}</a></li>' for i,t in enumerate(s,1))+'</ol></details>'
for i,v in enumerate(s,1):
 title,body=v.split('\n',1)
 h+=f'<article id="p{i}"><small>{i:02d} / {len(s)}</small><h2>{title}</h2>'
 for t in body.strip().split('\n\n'):
  if t.startswith('>'):
   r=t.replace('> ','').splitlines();h+='<aside><b>'+r[0]+'</b><br>'+'<br>'.join(r[1:])+'</aside>'
  else:h+='<p>'+re.sub(r'\*\*(.+?)\*\*',r'<strong>\1</strong>',escape(t))+'</p>'
 h+='<a href="#top">Back to questions ↑</a></article>'
 c.bookmarkPage(str(i));c.addOutlineEntry(title,str(i))
 label(46,797,'TEAM 32 BIT     /     AIDA FINALS',9,1,teal);label(480,797,f'{i:02d}   /   {len(s)}',10,1,teal)
 c.setStrokeColor(C(teal));c.line(46,781,549,781)
 q=p(title,21,True);y=761-q.wrap(503,150)[1];q.drawOn(c,46,y);y-=17
 for j in range(137,89,-1):
  z=j/10; blocks=list(items(body,z))
  if sum(n+z for _,n,_ in blocks)<y-44:break
 for q,n,special in blocks:
  y-=n
  if special:
   c.setFillColor(C(light));c.roundRect(46,y,503,n,6,stroke=0,fill=1);q.drawOn(c,61,y+12)
  else:q.drawOn(c,46,y)
  y-=z
 print(i,z,round(y));assert y>38
 label(46,25,'HOW OUR SIGN LANGUAGE SYSTEM WORKS',8,1,teal)
 c.showPage()
c.save();Path('Start_here.html').write_text(h+'</body></html>')
