"""Verify the original observation receipt ledger and make all 648 shutter commitments."""
from pathlib import Path
import hashlib
import json
import numpy as np
from window_schedule import absolute, decide, POLICIES

HERE=Path(__file__).resolve().parent
SOURCE=HERE.parent/'north-star-preview-confirm-v1'
read=absolute.read
save=absolute.save
MAP={'imu':(20,.020),'joint_encoders':(4,.020),'stance':(2,.005)}
FRAMES=range(30,48)


def verify_records(folder,truth):
    time,imu,q,ct,foot=truth
    records=read(folder/'sensor-packet-ledger.json')['rows']
    for row in records:
        stamp=row['measured_sim_s']; idx=round(stamp*200); kind=row['kind']
        vec={'imu':imu[idx],'joint_encoders':np.r_[q[idx],ct[idx]],'stance':np.r_[foot[idx].ravel(),ct[idx]]}[kind]
        step,delay=MAP[kind]
        assert idx%step==0 and abs(stamp-time[idx])<1e-7 and abs(row['available_sim_s']-stamp-delay)<1e-7
        assert hashlib.sha256(np.ascontiguousarray(vec,dtype='f4')).hexdigest()==row['values_sha256']
    return records


def one(folder):
    with np.load(folder/'physics/trajectory.npz') as f:
        time=f['time_s']
        raw=[f[k][0] for k in ('imu','joints','contacts_n','foot_position_b_m')]
    records=verify_records(folder,[time]+raw);imu,q,ct,_=raw
    packets=[e for e in read(folder/'preview-events.json')['events'] if e['kind']=='observer_received']
    assert len(packets)==1
    receipt=packets[0]; onset=receipt['packet']['apply_sim_s'];head=absolute.ServoMotion()
    rows=[];j=0
    for frame in FRAMES:
        center=(frame+.5)/30;lock=absolute.lock_time(center)
        while j<len(time) and time[j]<=lock+1e-10:
            head.telemetry(time[j],imu[j,:3],imu[j,3:],q[j,:12],q[j,12:],ct[j]);j+=1
        visible=receipt if receipt['sim_s']<=lock+1e-10 else None
        choices={k:decide(head,center,k,visible if k.startswith('C_') else None) for k in POLICIES}
        assert choices['S']['sensor_ready'] and all(choices[k]['score_px']==choices['S']['score_px'] for k in ('C_active','C_onset'))
        if center<onset or receipt['packet']['yaw_rad_s']==0:
            assert choices['S']['ms']==choices['C_active']['ms']==choices['C_onset']['ms']
        last={}
        for chan,(period,delay) in MAP.items():
            avail=[r for r in records if r['kind']==chan and r['available_sim_s']<=lock+1e-10]
            last_row=max(avail,key=lambda r:r['measured_sim_s'])
            expected=(np.floor((lock-delay+1e-10)*200/period)*period)/200
            assert abs(last_row['measured_sim_s']-expected)<1e-7
            last[chan]=dict(measured_s=last_row['measured_sim_s'],available_s=last_row['available_sim_s'],
                            values_sha256=last_row['values_sha256'],sample_after_onset=last_row['measured_sim_s']>onset+1e-10)
        rows.append(dict(frame_id=frame,center_s=center,lock_s=lock,source_latest=last,choices=choices,
                         observed_packet=visible and dict(sim_s=visible['sim_s'],wire_sha256=visible['wire_sha256'],packet=visible['packet'])))
    return dict(case=folder.name,rows=rows,ledger_rows_verified=len(records))


def main():
    (HERE/'schedules').mkdir(exist_ok=True)
    for folder in sorted((SOURCE/'cases').iterdir()):
        if not (folder/'sensor-packet-ledger.json').is_file():continue
        save(HERE/'schedules'/(folder.name+'.json'),one(folder))
    assert len(list((HERE/'schedules').glob('*.json')))==36

if __name__=='__main__':main()
