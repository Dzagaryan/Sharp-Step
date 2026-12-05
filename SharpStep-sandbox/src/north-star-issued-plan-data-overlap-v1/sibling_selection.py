"""First genuinely different command of each sibling pair with common prior physics."""
import json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent
read=lambda p:json.loads(p.read_text())
v=read(H/'checks.json');thr=v['dense_originalproxy']['threshold'];rows=[]
for pair in v['verified']['dense']['pairs']:
    names=[pair[k] for k in ('case_a','case_b')];on=pair['on_s'];cases=[]
    for case in names:
        base=R/'north-star-requested-exposure-dev-v1/scores'/(case+'.json');state=read(base);candidates=[x for x in state['frames'] if x['actual_call_s']<on-1e-9 and x['center_s']>=on-1e-9]
        if not candidates:cases.append(None);continue
        frame=candidates[0];i=frame['frame'];window=v['dense_originalproxy']['windows'][case][i//12]
        events=read(R/'north-star-dense-commands-dev-v1/cases'/case/'bus.json')['events']
        pkt=next(e for e in events if e['kind']=='observer_received' and e['packet']['plan_id']==frame['receipt_id'])
        assert abs(pkt['packet']['apply_sim_s']-on)<1e-9 and pkt['sim_s']<=frame['actual_call_s']+1e-9
        cases.append(dict(case=case,frame=i,center_s=frame['center_s'],lock_s=frame['actual_call_s'],received_s=pkt['sim_s'],new_yaw=pkt['packet']['yaw_rad_s'],ms=frame['ms'],window=window,high=window['ray']>=thr))
    same_inputs=(None not in cases)
    if same_inputs:
        assert cases[0]['ms']['H']==cases[1]['ms']['H']
        assert cases[0]['ms']['S']==cases[1]['ms']['S']
    rows.append(dict(case_pair=names,apply_s=on,cases=cases,different_exposure=False if not same_inputs else cases[0]['ms']['HP']!=cases[1]['ms']['HP'],both_high_and_supported=bool(same_inputs and all(x['high'] and x['window']['support']>0 for x in cases))))
(H/'sibling-selection.json').write_text(json.dumps(rows,indent=2)+'\n')
