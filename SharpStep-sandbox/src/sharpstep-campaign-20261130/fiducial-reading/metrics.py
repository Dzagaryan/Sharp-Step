import os,sys
import numpy as np
from paths import H,B,read,write
COLS=['eligible','useful','correct_id','corner_total','corner_count','false_frames','frames','false_outputs','outputs','negative_frames','negative_with_false','first_frame_targets','first_frame_useful','ever_targets','ever_useful','first_read_ms_sum','first_read_n','absent_scored_frames']
def evaluate(truth,preds):
 s=np.zeros(len(COLS));slices={k:np.zeros(2) for k in ('under18','size18to26','size26to35','over35','low_contrast','middle_contrast','high_contrast')};seen={};first={};outcomes=[]
 for j,(items,reads) in enumerate(zip(truth,preds)):
  eligible=[m for m in items if m['eligible']];printed={m['id']:m for m in items if m['id']>=0 and not m['absent']};negative=not bool(printed)
  s[0]+=len(eligible);s[6]+=1;s[8]+=len(reads);s[9]+=negative;s[17]+=int(not any(not m['absent'] for m in items));good={};false=[]
  for e in reads:
   ident=e['id'];geom=printed.get(ident);q=np.array(e['corners'])
   if geom is None or np.linalg.norm(q.mean(0)-np.mean(geom['corner'],axis=0))>max(4.,.25*geom['side_px']):
    false.append(ident);continue
   good[ident]=np.linalg.norm(q-np.array(geom['corner']),axis=1).mean()
  s[5]+=bool(false);s[7]+=len(false);s[10]+=negative and bool(false)
  if j==0:s[11]+=len(eligible)
  for m in eligible:
   i=m['id'];seen.setdefault(i,j);err=good.get(i);hit=err is not None and err<=2.
   if hit:first.setdefault(i,j)
   s[1]+=hit;s[2]+=err is not None
   if err is not None:s[3]+=err;s[4]+=1
   if j==0:s[12]+=hit
   size=m['side_px'];bucket='under18' if size<18 else 'size18to26' if size<26 else 'size26to35' if size<35 else 'over35'
   contrast=m['contrast'];level='low_contrast' if contrast<.35 else 'middle_contrast' if contrast<.6 else 'high_contrast'
   for tag in [bucket,level]:slices[tag]+=[1,hit]
  outcomes.append(dict(frame=j,n=len(eligible),correct=sorted(good),useful=sorted(i for i,e in good.items() if e<=2),false=false))
 s[13]=len(seen);s[14]=len(first);s[15]=sum((start-seen[i])*1000/30 for i,start in first.items());s[16]=len(first)
 return s,slices,outcomes
def get(phase):
 result={}
 for path in sorted((H/'events'/phase).glob('*.json')):
  d=read(path);key=path.stem
  if not d['available']:result[key]=None;continue
  gt=read(H/'captures'/phase/key/'truth.json');result[key]={}
  for label,pred in d['arms'].items():result[key][label]=evaluate(gt,pred)
 return result
def ratios(x):
 div=lambda a,b:float(x[a]/x[b]) if x[b] else None
 return dict(useful=div(1,0),correct_id=div(2,0),corner_error=div(3,4),false_frames=div(5,6),negative_false=div(10,9),cold=div(12,11),ever=div(14,13),first_read_ms=div(15,16))
def aggregate(dataset):
 methods={k.rsplit('/',1)[0] for row in dataset.values() if row is not None for k in row};out={}
 for m in sorted(methods):
  obs=[];sizes={};perlight={};ind={}
  for key,row in dataset.items():
   if row is None:continue
   match=[(k,v) for k,v in row.items() if k.rsplit('/',1)[0]==m]
   if not match:continue
   arr=np.sum([v[0] for k,v in match],axis=0);obs.append(arr);ind[key]=arr.tolist()
   for k,v in match:
    l=k.split('/')[-1];perlight.setdefault(l,[]).append(v[0])
    for n,r in v[1].items():sizes[n]=sizes.get(n,np.zeros(2))+r
  if not obs:continue
  a=np.stack(obs);s=a.sum(0);pos=a[:,0]>0
  out[m]=dict(primary=float(np.mean(a[pos,1]/a[pos,0])) if pos.any() else 0.,totals=s.tolist(),overall=ratios(s),individual=ind,lights={k:ratios(np.sum(v,axis=0)) for k,v in perlight.items()},by_size_contrast={n:v.tolist() for n,v in sizes.items()})
 return out
def freeze():
 d=get('dev');assert len(d)==6;tab=aggregate(d)
 def order(n):return (tab[n]['primary'],-tab[n]['overall']['corner_error'] if tab[n]['overall']['corner_error'] else -100.,-int(n.split('/')[2]))
 chosen={}
 for m in ['sharp','raw','photon','four','bmfour','compact','full']:
  candidates=[n for n in tab if n.split('/')[0]==m and tab[n]['overall']['false_frames']<=.01]
  if not candidates:raise ValueError(m+' has no eligible DET')
  chosen[m]=max(sorted(candidates),key=order)
 classical=max([chosen[m] for m in ('raw','photon','four','bmfour')],key=order);network=max([chosen[m] for m in ('compact','full')],key=order)
 requests={m:[(v.split('/')[1],bool(int(v.split('/')[2])))] for m,v in chosen.items()}
 # Preserve direct/multiframe and identical configuration across strongest contenders, plus original zero-correction baseline.
 for m in ['raw','photon','four','bmfour','compact','full','sharp']:
  c=chosen[m].split('/')[1];requests[m]+=[(c,False),(c,True)]
  for o in (classical,network):
   _,cfg,mu=o.split('/');requests[m].append((cfg,bool(int(mu))))
  requests[m]=sorted(set(requests[m]))
 requests['raw']=sorted(set(requests['raw']+[('stock',False),('strict',False),('tight',False)]))
 frozen=dict(chosen=chosen,classical=classical,network=network,requests=requests,selection='on 6 DEV choose maximum world-macro ID+2px under <=1% frames with false claims, tie by corners then direct',cpu='single core 26, no external movement',columns=COLS)
 write(H/'development.json',tab);write(H/'frozen.json',frozen)
if __name__=='__main__':freeze()
