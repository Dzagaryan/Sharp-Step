"""Check action hashes, controller input times, and the shared prefix across actual branches."""
from setup import *
from policy import goalrate
import hashlib,sys
def run(split):
    d=D/split;spec=read(d/'design.json');means={};out=[];hashes=[];N=0;bad=0;premax=0.;last=0.
    for family in sorted({v['family'] for v in spec['clips']}):
        siblings=[v for v in spec['clips'] if v['family']==family];assert len(siblings)==2
        for arm in spec['arms']:
            inputs=[]
            for c in siblings:
                src=d/'runs'/c['clip_id']/arm;log=read(src/'vision/audit.json');v=np.load(src/'vision/observations.npz');pkt=c['packet'];issue=pkt['issue']
                for x in log['writes']:
                    if x['ready'] is not None:
                        assert x['ready']<=x['t']+1e-10
                        ii=x['frame'];assert abs(log['images'][ii]['ready']-x['ready'])<1e-12
                        assert log['images'][ii]['center']+.04<=x['t']+1e-10
                    assert abs(x['vy']-goalrate(pkt,x['t']))<1e-7
                    if x.get('plan'):assert arm in ('plan','feedplan','wrong') and x['t']>=max(z['t'] for z in log['wire'] if z['kind']=='observer')-1e-10
                pre=v['clocks']<issue-1e-10
                inputs.append((v['position'][pre],v['orientation'][pre],v['gyro'][pre],v['rgb'][:max(1,int(issue*10))],np.array([r['u'] for r in log['writes'] if r['t']<issue-1e-10])))
                for path in [(src/'physics/trajectory.npz'),src/'vision/audit.json',src/'vision/observations.npz']:
                    if path.exists():hashes.append(hashlib.sha256(path.read_bytes()).hexdigest()+'  '+str(path.relative_to(d)))
            equal=True;row={}
            for lab,a,b in zip(['position','orientation','gyro','early_raw','yaw'],inputs[0],inputs[1]):
                if a.shape!=b.shape:equal=False;row[lab]=None;continue
                delta=np.max(abs(a.astype(float)-b.astype(float)),initial=0.)
                row[lab]=float(delta);equal&=(delta<1e-9)
            if not equal:bad+=1
            N+=1;out.append(dict(family=family,arm=arm,prefix_equal=bool(equal),**row))
    (d/'sources.sha256').write_text('\n'.join(hashes)+'\n');write(d/'prefixes.json',dict(compared=N,unequal=bad,rows=out))
if __name__=='__main__':run(sys.argv[1])
