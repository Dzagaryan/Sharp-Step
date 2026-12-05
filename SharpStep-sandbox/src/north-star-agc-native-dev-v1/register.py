from pathlib import Path
import random,json
ROOT=Path(__file__).resolve().parent;base=ROOT.parent/'north-star-light-switch-live-v1'
d=json.loads((base/'design.json').read_text());rng=random.Random(2026112691);arms=['R8','F8','L'];d['arms']=arms
d['conditions']={'R8':{'exposure':8,'policy':'fixed8','post':'RAW'},'F8':{'exposure':8,'policy':'fixed8','post':'Photon'},'L':{'exposure':None,'policy':'L','post':'Photon'}}
d['controls_without_observer']=[];d['model_source']='north-star-observed-light-pre-v1';d['calibration_source']=base.name;d['camera_phase_s']={k:-.006 for k in arms}
blocks=[(n,b,k) for n,b in d['assignments'] for k in ['go','stop']];rng.shuffle(blocks);rows=[]
for n,b,k in blocks:
    methods=arms[:];rng.shuffle(methods);rows.extend([[n,b,m,k] for m in methods])
d['order']=rows;d['wait_for_n_finished']=72
(ROOT/'design.json').write_text(json.dumps(d,indent=2)+'\n');(ROOT/'selected.json').write_text((base/'selected.json').read_text())
