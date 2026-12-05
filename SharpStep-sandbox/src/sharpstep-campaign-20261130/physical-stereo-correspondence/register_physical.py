from collections import Counter
import hashlib
import numpy as np
from source import *
def record(b,k,ii,t,rt,broad,hz,f):
    right=nearest(rt,t[ii[[0,5]]])
    assert max(abs(rt[right]-t[ii[[0,5]]]))<.002
    return dict(id=f,block=int(b),slot=int(k),hz=hz,left=ii.tolist(),right=right.tolist(),duration_s=float(t[ii[-1]]-t[ii[0]]),
                max_sync_ms=float(1000*max(abs(rt[right]-t[ii[[0,5]]]))),outside_prior_photometric=bool(not broad[ii[0]:ii[-1]+1].any()))
def register():
    doc={}
    for ride in RIDES:
        z=data(ride);t=z['left_t'];rt=z['right_t'];prior,stats=ranges(ride,z,False);strict,coverage=ranges(ride,z,True)
        inp=[]
        if ride=='short':
            # Reference availability is camera-independent; do not inspect speed or registration errors.
            with h5py.File(CACHE/'short/data.h5') as f:gt=f['ouster/hf_odom/t'][[0,len(f['ouster/hf_odom/t'])-1]]
            free=(~prior)&(t>=gt[0]+.02)&(t<=gt[-1]-.02)
            ids=np.flatnonzero(free);runs=[a for a in np.split(ids,np.flatnonzero(np.diff(ids)!=1)+1) if len(a)]
            for a in runs:
                if len(a)<12:continue
                b=min(7,int(8*np.median(a)/len(t)))
                if len(a)>=76 and not strict[a].any():
                    for slot,offset in enumerate((1,len(a)-38)):
                        j=int(a[offset]);ii=nearest(t,t[j]+np.arange(12)/30)
                        assert not strict[ii[0]:ii[-1]+1].any()
                        inp.append(record(b,slot,ii,t,rt,strict,30,f'{j}-30'))
                else:
                    j=int(a[(len(a)-12)//2]);ii=j+np.arange(12)
                    inp.append(record(b,0,ii,t,rt,strict,100,f'{j}-100'))
        else:
            use=strict.copy();eligible=[]
            for j in range(12,len(t)-50,3):
                ii=nearest(t,t[j]+np.arange(12)/30)
                if use[j:ii[-1]+1].any() or np.max(abs(t[ii]-(t[j]+np.arange(12)/30)))>.0055:continue
                eligible.append((j,ii))
            edges=np.linspace(0,len(t),9)
            for b in range(8):
                lo,hi=edges[b:b+2];candidates=[(j,ii) for j,ii in eligible if j>=lo and ii[-1]<hi]
                for k,p in enumerate(lo+(hi-lo)*(np.arange(8)+.5)/8):
                    for j,ii in sorted(candidates,key=lambda v:(abs(v[0]-p),v[0])):
                        if use[j-1:ii[-1]+2].any():continue
                        inp.append(record(b,k,ii,t,rt,strict,30,f'{j}-30'));use[j-1:ii[-1]+2]=True;break
                assert sum(a['block']==b for a in inp)==8
        ordered=sorted(inp,key=lambda y:y['left'][0])
        assert all(a['left'][-1]<b['left'][0] for a,b in zip(ordered,ordered[1:]))
        assert all(not prior[a['left'][0]:a['left'][-1]+1].any() for a in inp)
        assert all(a['outside_prior_photometric'] for a in inp) if ride=='long' else True
        doc[ride]=dict(windows=ordered,pose_exclusions=stats,strict_exclusions=coverage,counts=dict(Counter(v['hz'] for v in inp)))
    dst=HERE/'design.json'
    if dst.exists():assert read(dst)==json.loads(json.dumps(doc))
    else:write(dst,doc)
    print([(ride,v['counts'],sum(w['outside_prior_photometric'] for w in v['windows'])) for ride,v in doc.items()])
if __name__=='__main__':register()
