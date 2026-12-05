"""Describe switches, motor authority, phase of the physical response and conditioned gains on all assigned families."""
from pathlib import Path
import numpy as np
from evaluate import D,ORDER,est,write,read
def main():
    rows=read(D/'audit/branch-results.json');names=sorted({r['family'] for r in rows})
    out={};motion={}
    for mode in ORDER:
        labels=np.array([r['arm'][mode] for r in rows]);plan=np.array([r['arm']['plan'] for r in rows])
        loss=np.array([r['outcomes'][r['arm'][mode]]['loss']-r['outcomes'][r['arm']['plan']]['loss'] for r in rows]);switch=(labels!=plan)
        out[mode]=dict(different=int(sum(switch)),gain_when_different=float(np.mean(loss[switch])) if switch.any() else None,
                       better=int(sum(loss>1.e-8)),worse=int(sum(loss< -1.e-8)),
                       by_branch={v:float(np.mean([x for x,r in zip(loss,rows) if r['branch']==v])) for v in ('keep','zero','reverse')},
                       by_terrain={v:float(np.mean([x for x,r in zip(loss,rows) if r['surface']==v])) for v in ('flat','wave','uneven')})
        a=[r['outcomes'][r['arm'][mode]] for r in rows];q=[v for v in a if v['lane']!='zero']
        motion[mode]=dict(nonzero=len(q),different_joints_min_max=[min([v['different_joint_axes'] for v in q],default=0),max([v['different_joint_axes'] for v in q],default=0)],
                          mean_cm_timeline=np.mean([v['before_after_center_cm'] for v in a],axis=0).tolist(),
                          mean_abs_delta_heading_deg=np.mean([np.abs(v['before_after_yaw']) for v in a],axis=0).tolist(),
                          max_total_deg=float(max(v['term_angle_deg'] for v in a)),max_terminal_cm=float(max(v['term_position_cm'] for v in a)))
    dev=read(D.parent/'authority/results.json')
    groups={k:[e for e in dev if e['family']==k] for k in {v['family'] for v in dev}}
    devloss=np.array([[np.abs(r['errors_px192']) for r in g] for g in groups.values()])
    native=[r for r in rows if r['arm']['plan']>0]
    out_others=dict(original_dev_stabilization=dict(zero=np.mean(devloss[:,:,0]),oracle=np.mean(devloss.min(2)),
                     branch_blind=np.mean(devloss.mean(1).min(1)),ideal_same_by_family=[np.argmin(g,axis=1).tolist() for g in devloss]),
                    methods=out,motion=motion,steps_ms=rows[0]['trace']['steps_ms'])
    write(D/'switches.json',out_others)
if __name__=='__main__':main()
