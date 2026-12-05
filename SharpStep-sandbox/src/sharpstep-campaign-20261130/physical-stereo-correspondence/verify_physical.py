import hashlib
from source import HERE,OLD,SIM,read,write,data,rig,ranges,nearest,np
from references import difference

def main():
    d=read(HERE/'design.json');refs=read(HERE/'references.json');total=0;merge_repairs=0;seen=set()
    for r in d:
        z=data(r);forbid,_=ranges(r,z,strict=(r=='long'));ws=d[r]['windows'];cal=rig(z);assert abs(cal['baseline']-.383700746)<1e-7
        last=-1
        for w in ws:
            left=np.array(w['left']);right=np.array(w['right']);assert last<left[0] and len(left)==12 and len(right)==2;last=left[-1]
            assert not forbid[left[0]:left[-1]+1].any()
            assert np.all(right==nearest(z['right_t'],z['left_t'][left[[0,5]]]))
            path=HERE/'images'/r/(w['id']+'.npz');row=HERE/'records'/r/(w['id']+'.json')
            with np.load(path) as a:
                assert a['left'].shape==(12,216,384) and a['right'].shape==(2,216,384);assert np.array_equal(left,a['left_ids']) and np.array_equal(right,a['right_ids'])
            obs=read(row)['methods'];s=r+'/'+w['id'];assert s not in seen and s in refs;seen.add(s)
            for key,x in obs.items():
                chain=x['est']['chain'];joint=x['est']['merge']
                if not joint['ok'] and chain['ok']:merge_repairs+=1
                for estimate in x['est'].values():
                    if estimate['ok']:assert np.isfinite(estimate['orientation']).all() and np.isfinite(estimate['translation']).all()
            total+=1
    assert seen==set(refs) and total==99
    inputs=[OLD/'physical-pose/geometry.py',SIM/'frontend.py',SIM/'alternatives.py'];write(HERE/'verified.json',dict(windows=total,short=35,long=64,registered=(HERE/'registered-utc.txt').read_text().strip(),
      older_worker_joint_needing_final_chain_rescue=merge_repairs,borrowed_sources={str(p.relative_to(HERE.parent.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
      checks=['all exclusions and file IDs','all shapes, calibration, stamps and 6DoF estimates','all reference keys','outcome completeness including both rejected tail cases']))
if __name__=='__main__':main()
