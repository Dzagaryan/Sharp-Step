"""Counts of observable command events and sensor age; no RGB quality is used."""
import numpy as np
from envrun import ROOT,OLD
from bank import Bank
from data import dump
from summary_stats import save_rows

def main():
    out=[]
    for split in ("train","validation","fresh","reversal"):
        bank=Bank(split);items=[]
        for r in bank.routes:
            if r.change is None:
                with np.load(r.r["motion"]) as f:
                    avail=f["body_command_available_s"];yaw=f["body_command_m_s_rad_s"]
                    if yaw.ndim==3:yaw=yaw[0]
                    steps=avail[1:][np.abs(np.diff(yaw[:,2]))>=.1]
                close=(np.asarray(r.r["ids"])+.5)/30+.010
                change=np.array([np.any((steps>v-.1)&(steps<=v)) for v in close])
            else:change=r.change
            items.append(np.column_stack([r.strength,r.c[:,0,17],r.c[:,0,18],change,r.s[:,0,6],r.s[:,0,31],
                                          np.any(r.c[:,:,17]>.5,axis=1)]))
        a=np.concatenate(items)
        for group,mask in (("all",np.ones(len(a),bool)),("strong",a[:,0]>=4.37),("change",a[:,3]>.5)):
            rows=a[mask]
            if not len(rows):continue
            visible=rows[:,1]>.5
            out.append(dict(split=split,group=group,frames=len(rows),visible_plan=int(visible.sum()),
                        nonzero_visible_yaw=int((visible&(abs(rows[:,2])>.01)).sum()),plan_in_any_history=int((rows[:,6]>.5).sum()),
                        changed_yaw=int((rows[:,3]>.5).sum()),imu_age_ms_median=1000*np.median(rows[:,4]),
                        joint_age_ms_median=1000*np.median(rows[:,5])))
    (ROOT/"results").mkdir(exist_ok=True)
    save_rows(ROOT/"results"/"signal-coverage.csv",out)
if __name__=="__main__":main()
