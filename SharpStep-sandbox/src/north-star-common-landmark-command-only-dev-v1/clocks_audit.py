import json
from pathlib import Path
D=Path(__file__).resolve().parent
def rd(p):return json.loads(p.read_text())
records=[]
for p in sorted((D/'scores').glob('*.json')):
    case=rd(p);events=rd(D.parent/'north-star-fast-turn-preview-physics-dev-v1/physical'/p.stem/'wire.json')['events']
    pkt=next(x['packet'] for x in events if x['kind']=='observer')
    for r in case['history']:
        y=pkt['yaw_rad_s'];last=r['body_value'][2];diff=abs(y-last)
        row=dict(clip=p.stem,frame=r['frame'],signed_yaw_delta_rad_s=y-last,substantial_yaw_difference=diff>1e-6)
        for ms in ['8','20']:
            row[ms]={}
            for m in ['A','B']:
                a,b=r['pred'][m+ms],r['pred'][m+'P'+ms]
                row[ms][m]=dict(diff_pose=a['pose']!=b['pose'],diff_rgb=a['rgb']!=b['rgb'])
        records.append(row)
def count(mask):return sum(mask(r) for r in records)
summary=dict(assigned=len(records),yaw_larger_than_1e_minus6=count(lambda r:r['substantial_yaw_difference']),all_large_frame_ids=sorted({r['frame'] for r in records if r['substantial_yaw_difference']}),max_residual_small_rad_s=max(abs(r['signed_yaw_delta_rad_s']) for r in records if not r['substantial_yaw_difference']))
summary['by_head']={m+ms:{'changed_rgb':count(lambda r:r[ms][m]['diff_rgb']),'changed_rgb_with_substantial_yaw':count(lambda r:r['substantial_yaw_difference'] and r[ms][m]['diff_rgb']),'changed_pose':count(lambda r:r[ms][m]['diff_pose'])} for m in ('A','B') for ms in ('8','20')}
(D/'source-clock.json').write_text(json.dumps(dict(summary=summary,records=records),indent=1,sort_keys=True)+'\n')
