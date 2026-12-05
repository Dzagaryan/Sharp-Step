"""20ms motor period and 33⅓ms camera period repeat their relative position every 3 frames."""
import csv,time
import numpy as np
from receipts import H,D,read,save
while not all((H/'scores'/f"{s['clip_id']}.json").exists() for s in D['clips']):time.sleep(2)
out=[]
for phase in (0,5,10):
    specs=[s for s in D['clips'] if s['camera_phase_ms']==phase]
    for residue in (0,1,2):
        events=[];first=next(i for i in D['primary_frame_ids'] if i%3==residue)
        relm=(((first+.5)/30+.001*phase)*1000)%20
        if abs(relm-20)<1e-8:relm=0.
        for s in specs:
            rec=read(H/'scores'/f"{s['clip_id']}.json")['cases']
            f_b=read(H/'cases'/f"{s['clip_id']}-B-mid/events.json")['frames']
            for i in D['primary_frame_ids']:
                if i%3!=residue:continue
                b=rec['B-mid']['frames'][str(i)];v=rec['V-mid']['frames'][str(i)]
                src=f_b[i];complete=all(src['post_packets'][k][0]>=src['last_row_end_s']-1e-9 for k in ('imu','enc','contact'))
                k0,k1=b['consumed_tick'],v['consumed_tick']
                events.append(dict(ready_gain=v['ready_ms']-b['ready_ms'],ticks=None if k0 is None or k1 is None else k1-k0,fresh_B=complete,wait_V=v['sensor_wait_ms']))
        sel=[r for r in events if r['ticks'] is not None]
        out.append(dict(phase_ms=phase,frame_id_mod3=residue,center_mod20_ms=round(relm,4),assigned=len(events),earlier_B=sum(r['ticks']>0 for r in sel),same=sum(r['ticks']==0 for r in sel),later_B=sum(r['ticks']<0 for r in sel),missing=len(events)-len(sel),B_all_sensors_fresh=sum(r['fresh_B'] for r in events),median_B_RGB_lead_ms=float(np.median([r['ready_gain'] for r in events])),median_V_sensor_wait_ms=float(np.median([r['wait_V'] for r in events]))))
with (H/'frame-cycle.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
