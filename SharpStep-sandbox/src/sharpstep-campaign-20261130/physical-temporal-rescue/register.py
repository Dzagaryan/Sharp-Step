import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
PRE=HERE.parent/'physical-temporal-pose'
sys.path.insert(0,str(PRE))
from modules import OLD,write
from source_rgb import windows,nearest,ride_info
from anymal_pose import SPEC,CACHE,read

def conflicts(a,b,ranges):return any(a<=hi and lo<=b for lo,hi in ranges)
def choose_grid(values,slots,boundaries,interval,excluded):
    used=[];kept=[]
    for k,(lo,hi) in enumerate(zip(boundaries,boundaries[1:])):
        sl=np.linspace(lo,hi,slots+1)
        for i,(s,e) in enumerate(zip(sl,sl[1:])):
            target=(s+e)/2
            jj=values[(values>=s)&(values<e)]
            for j in sorted(jj,key=lambda v:(abs(v-target),v)):
                a,b=interval(j)
                if a<lo or b>hi or conflicts(a,b,excluded+used):continue
                used.append((a,b));kept.append((k,i,j));break
    return kept
def main():
    res={};d,_,_,_,_=ride_info('holdout');t=d['left_t']
    old=[]
    for b,k,ii in windows('holdout'):
        old.append((int(ii[0])-11,int(ii[-1])))
    arch=json.loads((OLD/'physical-pose-rescue/design.json').read_text())['holdout']['windows']
    old.extend((w['left_ids'][0],w['left_ids'][-1]) for w in arch)
    target=json.loads((HERE.parent/'physical-target-at-time/design.json').read_text())['holdout']['windows']
    old.extend((w['left'][0],w['left'][-1]) for w in target)
    r=choose_grid(np.arange(20,len(t)-130,5),12,np.linspace(0,len(t)-1,9),lambda v:(v-11,v+122),old)
    res['holdout']=[dict(b=b,i=i,j=int(j),ids=nearest(t,t[j]+np.arange(37)/30).tolist()) for b,i,j in r]
    res['calibration']=[dict(b=b,i=i,j=int(ii[0]),ids=ii.tolist()) for b,i,ii in windows('calibration')]
    anymal={}
    for tag in SPEC['holdout']:
        old_any=[(a-3,a+10) for a in (106,206,306,406,506,606)]
        a=choose_grid(np.arange(103,689),16,[100,700],lambda j:(j-3,j+12),old_any)
        anymal[tag]=[dict(b=b,i=i,j=int(j),ids=list(range(int(j),int(j)+13))) for b,i,j in a]
    res['anymal']=anymal
    write(HERE/'design.json',res)
    print('go dev',len(res['calibration']),'go confirm',len(res['holdout']),'bins',np.bincount([r['b'] for r in res['holdout']]),
          'anymal',[len(v) for v in anymal.values()])
if __name__=='__main__':main()
