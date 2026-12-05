"""Read the already frozen optical actions; count plan-changing times before motor application."""
import json
from pathlib import Path
H=Path(__file__).resolve().parent;R=H.parent
read=lambda p:json.loads(p.read_text())
def main():
    audit=read(H/'checks.json');u=audit['dense_originalproxy'];T=u['threshold'];ans={}
    for case,wins in u['windows'].items():
        phys=R/'north-star-dense-commands-dev-v1/cases'/case
        bus={q['packet']['plan_id']:q for q in read(phys/'bus.json')['events'] if q['kind']=='observer_received'}
        frames=read(R/'north-star-requested-exposure-dev-v1/scores'/(case+'.json'))['frames']
        rows=[]
        for f in frames:
            known=bus.get(f['receipt_id']);can=bool(known and known['sim_s']<=f['actual_call_s']+1e-9 and f['actual_call_s']<known['packet']['apply_sim_s']-1e-9)
            w=wins[f['frame']//12]
            rows.append(dict(frame=f['frame'],w0=w['start'],near=w['support'],high=w['ray']>=T,lead=can,
                yaw=None if not known else known['packet']['yaw_rad_s'],old_action_changes=f['ms']['S']!=f['ms']['P'],full20_action_changes=f['ms']['H']!=f['ms']['HP']))
        ans[case]=dict(lead=len([x for x in rows if x['lead']]),
            preapply_nonneutral=len([x for x in rows if x['lead'] and x['yaw']!=0]),
            preapply_s_p_changes=sum(x['lead'] and x['old_action_changes'] for x in rows),
            preapply_h_hp_changes=sum(x['lead'] and x['full20_action_changes'] for x in rows),
            high_near_preapply_h_hp_changes=sum(x['lead'] and x['full20_action_changes'] and x['high'] and x['near']>0 for x in rows),
            rows=rows)
    (H/'eligibility.json').write_text(json.dumps(ans,indent=2)+'\n')
if __name__=='__main__':main()
