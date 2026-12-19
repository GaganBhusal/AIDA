"""Standalone figure regeneration. Requires NumPy and Matplotlib only."""
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np,json
from pathlib import Path
from matplotlib.patches import FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap
D=Path(__file__).resolve().parent
dest=D/'figures'; dest.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'text.color':'#182f45','axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'xtick.color':'#425668','ytick.color':'#20394e','svg.fonttype':'none','pdf.fonttype':42})
navy='#173650';green='#00776f';rust='#b44b2e';blue='#365da8';muted='#53677b'
data=json.loads((D/'figure_data.json').read_text())
def setup(title,sub):
 f=plt.figure(figsize=(10,5.4))
 f.text(.035,.902,title,fontsize=17,weight='bold')
 f.text(.035,.837,sub,fontsize=10.6,color=muted)
 return f
def emit(f,k):
 for ext in ('png','svg','pdf'):
  f.savefig(dest/f'{k}.{ext}',dpi=300,bbox_inches='tight',pad_inches=.13,facecolor='white')
 plt.close(f)
for k,g in data.items():
 kind=g['kind'];names=g['names'];cols=g['cols'];n=len(names);f=setup(g['title'],g['desc'])
 if kind in ['matrix','counts']:
  ax=f.add_axes([.035,.095,.93,.68]);ax.axis('off')
  z=np.array(g['data']);w=.64/len(cols)
  for j,c in enumerate(cols):
   ax.text(.36+(j+.5)*w,.935,c,ha='center',va='center',fontsize=10.3,weight='bold')
  for i,name in enumerate(names):
   y=.86-(i+.5)*.85/n
   ax.text(.006,y,name,va='center',size=10.5,weight='bold' if name=='Cross' else 'normal')
   for j,v in enumerate(z[i]):
    val=(v-z[:,j].min())/max(1e-7,np.ptp(z[:,j]))
    color=green if val>.9999 else plt.cm.BuGn(.04+.31*val)
    ax.add_patch(plt.Rectangle((.36+j*w+.002,y-.394/n),w-.004,.788/n,color=color,lw=0))
    ax.text(.36+(j+.5)*w,y,str(int(v)) if kind=='counts' else f'{v:.5f}',ha='center',va='center',color='white' if val>.9999 else navy,weight='bold' if val>.9999 else 'normal',size=10.7)
  f.text(.035,.024,'Darker shading marks higher values within each column.',color=muted,size=9)
 elif kind in ('bars','bar','pct'):
  ax=f.add_axes([.285,.155,.67,.615]);z=np.array(g['data']);m=len(cols);mx=z.max()
  for j,c in enumerate(cols):
   y=np.arange(n)+(j-(m-1)/2)*.32
   ax.barh(y,z[:,j],height=.27 if m>1 else .59,color=[green if i==n-1 else navy for i in range(n)] if m==1 else [navy,green][j],label=c)
   for i,v in enumerate(z[:,j]):ax.text(v+.014*mx,y[i],f'{v:.2f}%' if kind=='pct' else f'{v:.5f}',va='center',size=10,weight='bold')
  ax.set_yticks(range(n),names,fontsize=10);ax.invert_yaxis();ax.set_xlim(0,1.22*mx)
  ax.set_axisbelow(True);ax.grid(axis='x',color='#dee7e9');ax.tick_params(length=0,pad=6)
  if m>1:ax.legend(frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.42,-.285))
  else: ax.set_xlabel(cols[0],labelpad=9)
 elif kind=='shares':
  ax=f.add_axes([.04,.08,.92,.68]);ax.axis('off')
  for i,(a,b) in enumerate(g['data']):
   y=.8-i*.32;r=a/(a+b)
   ax.text(0,y+.087,names[i],weight='bold')
   ax.text(1,y+.087,f'{cols[2*i]}  {a:,}   /   {cols[2*i+1]}  {b:,}',ha='right',size=10)
   for x,w,c in [(0,r,navy),(r,1-r,green)]:
    ax.add_patch(plt.Rectangle((x,y-.103),w,.15,color=c))
    ax.text(x+w/2,y-.028,f'{100*w:.1f}%',color='white',va='center',ha='center',weight='bold')
 elif kind=='ci':
  ax=f.add_axes([.245,.18,.69,.56]);ax.axvline(0,color='#758898',ls='--')
  for i,(v,a,b) in enumerate(g['data']):
   c=green if i<2 else blue
   ax.plot([a,b],[i,i],lw=3,color=c,marker='|',ms=12);ax.scatter([v],[i],s=80,color=c,edgecolor='white',zorder=4)
   ax.text(v,i-.195,f'{v:+.5f}',ha='center',va='bottom',size=10)
  ax.set_yticks(range(n),names);ax.set_ylim(n-.6,-.72);ax.set_xlim(-.009,.011);ax.set_xlabel('Difference in combined score',labelpad=9);ax.tick_params(length=0,pad=7)
 elif kind=='curve':
  ax=f.add_axes([.11,.15,.83,.59])
  for i,(xx,yy) in enumerate(g['data']):
   c=[green,blue][i];ax.plot(xx,yy,lw=2.4,marker='o',ms=7,label=names[i],color=c)
   for x,y in zip(xx,yy):ax.text(x,y+.005,f'{y:.4f}',ha='center',color=c,size=9.8)
  ax.set_xlim(40,1610);ax.set_ylim(.12,.237);ax.grid(axis='y',color='#dce5e9');ax.legend(loc='upper left',frameon=False,ncol=2);ax.set_xlabel('Optimizer updates');ax.set_ylabel('Task score')
 emit(f,k)
f=setup('How Cross makes a prediction','Each clip follows one branch. The final file contains both tasks.')
ax=f.add_axes([.03,.03,.94,.75]);ax.axis('off')
for i,(x,c,heading,lines) in enumerate([(0.01,green,'01   /   Sentence translation',['Correct the camera frame and encode 96 steps','Score words with four translator checkpoints','Blend word scores, then choose length and order','50 Nepali sentences']),(.515,blue,'02   /   Isolated sign recognition',['Align and trim both query and references','Encode 48 steps and pool into 16 intervals','Match the ordered intervals with DTW','124 single sign labels'])]):
 ax.text(x+.222,.93,heading,ha='center',weight='bold',color=c,size=12)
 for j,t in enumerate(lines):
  y=.72-j*.212
  ax.add_patch(FancyBboxPatch((x,y),.446,.137,boxstyle='round,pad=0.006,rounding_size=0.014',facecolor=c if j==3 else '#f1f6f8',edgecolor=c,lw=1))
  ax.text(x+.223,y+.068,t,ha='center',va='center',size=9.45,weight='bold' if j==3 else 'normal',color='white' if j==3 else navy)
  if j<3:ax.annotate('',xy=(x+.223,y-.072),xytext=(x+.223,y-.006),arrowprops=dict(arrowstyle='->',color=c))
emit(f,'17_pipeline')
f=setup('How DTW matches a movement at two speeds','Schematic example · both signals are synthetic')
a=np.array([0,0,.1,.3,.8,1,1,.8,.3,.1,0,0,0,0,0,0])
b=np.array([0,0,0,0,.1,.3,.8,1,1,1,.8,.3,.1,0,0,0])
ax=f.add_axes([.07,.21,.405,.51])
for y,c,t in [(a,green,'Query'),(b,blue,'Reference')]:ax.plot(range(1,17),y,color=c,lw=2.5,label=t,marker='o',ms=4)
ax.legend(frameon=False,ncol=2,loc='upper center',bbox_to_anchor=(.5,1.24));ax.set_xlabel('Time interval');ax.set_ylabel('Movement value');ax.set_xticks([1,4,8,12,16]);ax.grid(axis='y',color='#dce7e9')
ax=f.add_axes([.56,.17,.385,.585]);cost=np.abs(a[:,None]-b[None,:]);dp=np.full((17,17),np.inf);dp[0,0]=0;parent={}
for i in range(1,17):
 for j in range(max(1,i-4),min(17,i+5)):
  v=cost[i-1,j-1];opts=[(dp[i-1,j-1]+2*v,(i-1,j-1)),(dp[i-1,j]+v,(i-1,j)),(dp[i,j-1]+v,(i,j-1))]
  dp[i,j],parent[i,j]=min(opts,key=lambda r:r[0])
p=(16,16);path=[]
while p!=(0,0):path.append(p);p=parent[p]
y,x=zip(*path);ax.imshow(cost,origin='lower',extent=[.5,16.5,.5,16.5],cmap='Blues',vmin=0,vmax=1.3)
ax.plot([1,16],[1,16],ls='--',color=navy,label='Fixed timing');ax.plot(x,y,color=rust,lw=2.4,label='DTW');ax.set_xlabel('Reference interval');ax.set_ylabel('Query interval');ax.set_xticks([1,4,8,12,16]);ax.set_yticks([1,4,8,12,16]);ax.legend(loc='upper left',frameon=True,fontsize=8.4)
f.text(.035,.025,'Pale cells indicate similar movement. The orange path pairs similar values when one clip lags behind.',size=10,color=muted)
emit(f,'18_dtw')
