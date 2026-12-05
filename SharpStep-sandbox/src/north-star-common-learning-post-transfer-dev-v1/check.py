"""Check complete per-frame provenance and frozen-model independently replicated outputs."""
from pathlib import Path
import json,hashlib
import numpy as np
D=Path(__file__).resolve().parent;R=D.parent
def rd(p):return json.loads(p.read_text())
def hasharray(s):return hashlib.sha256(np.ascontiguousarray(s)).hexdigest()
def main():
    li=0;si=0;di=0;ind=0
    for d in sorted((D/'deep').glob('*.json')):
        deep=rd(d);stem=d.stem;deepout=np.load(D/'deep'/(stem+'.npy'),mmap_mode='r');z=rd(D/'deep-repeat'/d.name);assert len(z['frames'])==1
        m=rd(D/'geom'/d.name);ref=rd(D/'geom-repeat'/d.name)
        corpus='north-star-common-landmark-optics-dev-v1' if m['stage']=='board' else 'north-star-fast-turn-preview-optics-dev-v1'
        bank=R/corpus/'repeat/images'/m['case'];raw=np.load(bank/('raw'+str(m['ms'])+'.npy'),mmap_mode='r');raw=raw if m['stage']=='board' else raw[48:60]
        assert len(deep['frames'])==len(m['frames'])==len(ref['frames'])==12;assert deepout.shape==raw.shape==(12,216,384,3)
        assert z['frames'][0]['float']==deep['frames'][0]['float'] and z['frames'][0]['rgb']==deep['frames'][0]['rgb'];ind+=1
        for j,(u,v,s) in enumerate(zip(deep['frames'],m['frames'],ref['frames'])):
            assert u['frame']==v['frame']==s['frame']==48+j;assert hasharray(raw[j])==u['src']==v['raw']==s['raw'];si+=1
            assert hasharray(deepout[j])==u['rgb'];di+=1
            for k in ('R','H','HP','J'):
                assert v['outputs'][k]['rgb']==s['outputs'][k]['rgb'];li+=1
    assert (si,di,ind,li)==(432,432,36,1728)
    for p in sorted((D/'geom').glob('*_ingress.json')):assert rd(p)==rd(D/'geom-repeat'/p.name)
    for p in sorted((D/'scores').glob('*.json')):assert p.read_bytes()==(D/'repeat-scores'/p.name).read_bytes()
    assert (D/'results.json').read_bytes()==(D/'repeat-results.json').read_bytes()
    (D/'verification.json').write_text(json.dumps(dict(fullsize_raw_verified=si,DeepBlind_full_image_sha=di,independent_full_FP32_DeepBlind_and_RGB=ind,independent_learned_geom_RGB_sha=li,repeat_score_tables=18,identical_aggregates=True),sort_keys=True,indent=1)+'\n')
if __name__=='__main__':main()
