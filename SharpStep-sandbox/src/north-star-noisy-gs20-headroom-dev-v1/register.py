from pathlib import Path
import json,numpy as np
D=Path(__file__).resolve().parent;R=D.parent
def rd(f):return json.loads(f.read_text())
def dump(f,o):f.write_text(json.dumps(o,indent=1,sort_keys=True,allow_nan=False)+'\n')
def spec(i):
    assert 1<=i<=50
    s=rd(R/'go2-gs-corpus-v1'/'clips'/f'{i:02d}.json')
    assert s['split']==('train' if i<=40 else 'validation');return s
def orig(i):
    assert 1<=i<=50
    return rd(R/'north-star-original-motion-range-v1'/'scores'/f'corpus-{i:02d}.json')['data']['20']
if __name__=='__main__':
    q=float(np.quantile([w['ray'] for i in range(1,41) for w in orig(i)['windows']],.75));assert q==1.9910740651307515
    jobs={}
    for i in [*range(1,9),*range(41,51)]:
        s=spec(i);win=orig(i)['windows'];jobs[s['clip_id']]=dict(split=s['split'],selected=[w['first'] for w in win if w['ray']>=q],from_count=len(win),seed=s['scene_seed'])
    dump(D/'design.json',dict(jobs=jobs,train_q75=q,lights=[1000,200],ms=[8,20],source_ids='TRAIN 01–08 sanity, all VAL 41–50; TRAIN 01–40 for frozen S regression and Q75 only'))
