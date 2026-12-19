from reportlab.pdfgen import canvas
from reportlab.pdfbase import pdfmetrics as fm
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.colors import HexColor as C
from reportlab.platypus import Paragraph, Table,TableStyle,Image
from pathlib import Path
from html import escape
import re
for key,style in [('D',''),('DB','-Bold')]:
 fm.registerFont(TTFont(key,'/usr/share/fonts/truetype/dejavu/DejaVuSans'+style+'.ttf'))
fm.registerFontFamily('D',normal='D',bold='DB')
c=canvas.Canvas('Cross.pdf',pagesize=(595,842))
c.setTitle('How Cross reached 0.20539 | AIDA 2026 study guide')
c.setAuthor('Team 32 bit • Personal study notes')
navy='#14344B';teal='#00756E';light='#EAF4F3'
def label(x,y,t,sz=10,b=0,col=navy):
 c.setFillColor(C(col));c.setFont('DB' if b else 'D',sz);c.drawString(x,y,t)
def page(i):
 c.setFillColor(C(teal));c.rect(0,834,595,8,fill=1,stroke=0)
 label(39,801,'AIDA 2026     /     NEPALI SIGN LANGUAGE                                     TEAM 32 BIT     •     STUDY NOTES',8.5,1,teal)
 label(39,23,'19 DEC 2026      /      FINALS                                                                          CROSS     •     %02d   /   21'%(i+1),8.4,1,teal)
def para(t,z,b=False,col=navy):
 t=re.sub(r'\*\*(.+?)\*\*',r'<b>\1</b>',escape(t))
 t=re.sub(r'\[([^]]+)\]\((https[^)]+)\)',r'<a color="#00756E" href="\2"><u>\1</u></a>',t)
 return Paragraph(t,ParagraphStyle('body',fontName='DB' if b else 'D',fontSize=z,leading=z*1.38,textColor=C(col)))
s=Path('GUIDE.md').read_text().split('\n## ')[1:]
page(0); label(39,735,'How Cross reached 0.20539',30,1)
label(40,699,'A personal guide to the data, experiments and predictions',14,0,teal)
for i,(k,v) in enumerate([('PUBLIC SCORE','0.20539'),('FIVE-FOLD MEAN','0.20355'),('TEST ANSWERS','174')]):
 x=39+i*175;c.setFillColor(C(light));c.roundRect(x,585,165,78,5,stroke=0,fill=1)
 label(x+12,638,k,9,1,teal);label(x+12,602,v,20,1)
label(40,542,'READING MAP     /     SELECT A SECTION TO JUMP TO IT',10,1,teal)
for i,t in enumerate(s,1):
 y=514-22*(i-1);label(40,y,t.split('\n')[0],10.4);label(534,y,str(i+1),10,1,teal)
 c.linkRect('',str(i),(40,y-4,555,y+12),relative=0,thickness=0)
c.showPage()
def build(section,z):
 if section.lstrip().startswith('Two trackers'):
  section=section[:section.index('| Source')]+'Among visible pairs on test clips, large wrist gaps fell from 12,258 to 156 of 12,281 in translation and from 17,374 to 28 of 17,417 in recognition. Training counts were unchanged.\n\n'+section[section.index('**What the correction'):]
 items=[]
 for part in section.strip().split('\n\n'):
  if part.startswith('!['):
   q=Image(re.search(r'\((.*)\)',part)[1]);fac=min(515/q.imageWidth,(z*(20 if section.lstrip().startswith("Two trackers") else 24))/q.imageHeight)
   q.drawWidth=q.imageWidth*fac;q.drawHeight=q.imageHeight*fac
  elif part.startswith('|'):
   rows=[x[1:-1].split('|') for x in part.splitlines()];del rows[1]
   widths={2:[.31,.69],3:[.36,.30,.34],4:[.25,.21,.34,.20],5:[.3,.16,.16,.16,.22]}[len(rows[0])]
   if 'Mean change' in part:widths=[.45,.19,.36]
   if 'Task | Labeled' in part:widths=[.33,.18,.18,.31]
   if 'Pairs exceeding' in part:widths=[.33,.44,.23]
   q=Table([[para(v.strip(),z*.82,j==0,'#ffffff' if j==0 else navy) for v in row] for j,row in enumerate(rows)],colWidths=[517*w for w in widths])
   q.setStyle(TableStyle([('VALIGN',(0,0),(-1,-1),'TOP'),('BACKGROUND',(0,0),(-1,0),C(navy)),('ROWBACKGROUNDS',(0,1),(-1,-1),[C(light),C('#F7F9FA')]),('TOPPADDING',(0,0),(-1,-1),4),('BOTTOMPADDING',(0,0),(-1,-1),4)]))
  elif part.startswith('- ') or part.startswith('1. '):
   for line in part.splitlines():items.append((para(re.sub('^- ','•  ',line),z),z*.6))
   continue
  else:q=para(part,z)
  items.append((q,z*.9))
 return [(q,*q.wrap(517,1000),space) for q,space in items]
for i,t in enumerate(s,1):
 title,body=t.split('\n',1);page(i);c.bookmarkPage(str(i));c.addOutlineEntry(title,str(i))
 label(39,759,title,18 if len(title)<46 else 16,1)
 for u in range(118,64,-1):
  items=build(body,u/10)
  if sum(h+space for q,w,h,space in items)<689:break
 y=733
 for q,w,h,space in items:
  y-=h;q.drawOn(c,39+(517-w)/2,y);y-=space
 print(i,u,y)
 assert y>35
 c.showPage()
c.save()
