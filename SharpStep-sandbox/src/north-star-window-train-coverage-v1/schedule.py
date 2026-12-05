import json
from pathlib import Path
P=Path(__file__).resolve().parent
clips=[d for d in json.loads((P.parent/'go2-gs-corpus-v1/design.json').read_text())['clips'] if d['split']=='train']
assert len(clips)==len(set(d['seed'] for d in clips))==40
rows=[dict(clip=d['clip_id'],seed=d['seed'],group=d['trajectory_group_id'],profile=d['profile'],surface=d['surface'],scene_seed=d['scene_seed'],
           windows=[dict(start=s,end=s+11) for s in range(0,144,12)],remainder=list(range(144,150))) for d in clips]
(P/'schedule.json').write_text(json.dumps(dict(dataset='go2-gs-corpus-v1/train',selection='all with fixed starts; group resampling by seed only',
    seed_count=40,full_windows=480,total_frames=6000,unused_for_endpoint=240,cases=rows),indent=2)+'\n')
