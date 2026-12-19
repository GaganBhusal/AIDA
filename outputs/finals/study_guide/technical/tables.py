from pathlib import Path as P
import json,glob
read=lambda p:json.loads(P('../../benchmarks',p).read_text())
def table(head,rows):
 return '\n'.join('| '+' | '.join(f'{x:.5f}' if isinstance(x,float) else str(x) for x in row)+' |' for row in [head,['---']*len(head)]+rows)
def build():
 h=read('hold_study/scores.json')['summary']
 w=read('warp_study/summary.json')['summary']
 m=read('warp_study/cross.json')
 result={}
 head=['Recipe','T1','T2','Joint','Shift','Replay','Shift replay']
 for key,d,s in [('HOLD',h,'mean'),('WARP',w,'means')]:
  rows=[]
  for k,z in d['clean']['five'][s].items():
   rows.append([k,*z,d['stress']['five'][s][k][2],d['clean']['replay'][s][k][2],d['stress']['replay'][s][k][2]])
  if key=='WARP':rows.append(['Cross',*m['clean']['five']['means'],m['stress']['five']['means'][2],m['clean']['replay']['means'][2],m['stress']['replay']['means'][2]])
  result[key]=table(head,rows)
 result['FOLDS']=table(['Split','T1','T2','Combined','T1 shift','T2 shift','Joint shift'],[[k,*v,*m['stress']['folds'][k]] for k,v in m['clean']['folds'].items()]+[[k,*m['clean'][k]['means'],*m['stress'][k]['means']] for k in ['five','later']])
 return result
if __name__=='__main__':print(build()['HOLD'])
