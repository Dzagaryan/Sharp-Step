import numpy as np
from data import H,ROOT,channel,FEET,SPLIT,write
from engine import load
def main():
    result={}
    for name in SPLIT['holdout']:
        folder=ROOT/'cache/grandtour-exposure'/name
        t,*states=channel(folder,'anymal_state_state_estimator',['timestamp']+[f+'_state' for f in FEET])
        t=t-channel(folder,'hdr_front',['timestamp'])[0][0]
        d=load(name);c=d['cut'][:,0];repeated=d['period'][:,0,4]>=.5
        counts=[]
        for state in states:
            s=state.reshape(-1);up=t[np.flatnonzero((s[:-1]==0)&(s[1:]==1)&(np.diff(t)<.021))+1]
            counts.append(up.searchsorted(c,'right')-up.searchsorted(c-2,'left'))
        count=np.stack(counts,axis=1);walk=(count.sum(1)>=3)&((count>0).sum(1)>=2)
        stages={}
        with np.load(H/'evaluation'/(name+'-traces.npz')) as saved:
            for typ,ok in [('walking',walk),('repeated',walk&repeated),('other',~walk)]:
                outcomes={k[:-5]:v[ok].mean(0).tolist() for k,v in saved.items() if k.endswith('_loss') and ok.any()}
                stages[typ]=dict(n=int(ok.sum()),outcomes=outcomes)
        result[name]=stages
    write(H/'walking.json',result)
if __name__=='__main__':main()
