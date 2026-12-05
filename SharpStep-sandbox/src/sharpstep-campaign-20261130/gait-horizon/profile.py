from pathlib import Path
import numpy as np
from data import H,ROOT,channel,FEET,SPLIT,write
from engine import load
from summarize import stat
def run():
    edges=np.arange(-.10,.10001,.010);profiles={}
    for name in SPLIT['holdout']:
        folder=ROOT/'cache/grandtour-exposure'/name
        t,*states=channel(folder,'anymal_state_state_estimator',['timestamp']+[f+'_state' for f in FEET]);t-=channel(folder,'hdr_front',['timestamp'])[0][0]
        up=[]
        for state in states:
            s=state.reshape(-1);up.append(t[1:][(s[:-1]==0)&(s[1:]==1)&(np.diff(t)<.021)])
        e=np.unique(np.concatenate(up));d=load(name);x=d['actual'].ravel();j=e.searchsorted(x)
        a=e[np.maximum(0,j-1)];b=e[np.minimum(len(e)-1,j)];nearest=np.where(abs(x-a)<=abs(x-b),a,b)
        lag=x-nearest;res=(d['cost']-d['cost'].mean(2,keepdims=True)).ravel();values=[]
        for l,h in zip(edges,edges[1:]):
            m=(lag>=l)&(lag<h);values.append([int(m.sum()),float(res[m].mean()) if m.any() else None])
        profiles[name]=values
    curve=[]
    for i in range(len(edges)-1):
        valid=[p[i][1] for p in profiles.values() if p[i][1] is not None]
        curve.append(stat(valid))
    write(H/'impact-profile.json',dict(signed_bins_s=edges.tolist(),per_mission=profiles,within_slot_rotational_spread_degrees=curve))
if __name__=='__main__':run()
