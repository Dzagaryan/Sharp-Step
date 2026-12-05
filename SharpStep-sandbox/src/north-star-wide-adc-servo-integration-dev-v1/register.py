from pathlib import Path
import json,random
r=Path(__file__).resolve().parent
d=json.loads((r.parent/'north-star-moving-target-anticipation-dev-v1/design.json').read_text())
known=['anticipate-01','anticipate-04','anticipate-02']
d['clips']=[next(v.copy() for v in d['clips'] if v['clip_id']==n) for n in known]
for q,s in zip(d['clips'],[(5000,50,31,.001),(50,5000,40,-.001),(1000,1000,34,0)],strict=True):
 a,b,i,o=s;q.update(before=a,after=b,switch_frame=i,switch_s=(i+.5)/30+o)
 q['command_waypoints'][-1][0]=2.48
pilot=[[known[0],a] for a in ('S8','C8')]
arm=['base8','S8','C8','LS']
others=[[n,a] for n in known for a in arm if [n,a] not in pilot];rng=random.Random(14049287);rng.shuffle(others)
d.update(arms=arm,duration_s=2.48,frames=72,primary_frames=60,pilot=pilot,main_order=others,assignments=pilot+others,optics_phase_s=0,
    pixel_metric_focal=276.,measurement_tolerance_pxwide=16,history_source='own applied 12D; prior published body yaw and 12 targets',
    engineering=['each p95 tick debt <=10ms','terminal debt<=20ms','RTF>=0.98','FPS>=29.4','center period p95<=45ms','72 full camera RGB delivered/retired, explicitly count displaced and missing; primary must have >=95% motor receipts'],
    angular_epe_factor=d['original_fx_px']/d['wide_fx_px']/2)
(r/'design.json').write_text(json.dumps(d,indent=2)+'\n')
