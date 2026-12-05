"""Actual frame IDs, actuator inputs, full artifact hashes, and deployed sensor/exposure evidence."""
import csv,hashlib,json,sys
from pathlib import Path
from native_receipts import D,H,read,save,receipt
import numpy as np
sys.path.insert(0,str(H.parent/'four-stage-adaptive-command-slow-live-v1'))
import evaluate_run as previous
previous.H=H;previous.D=D
def main():
    cases={};index={};frames=[]
    for spec in D['clips']:
        rid=spec['clip_id'];arm='B-gyro';case=H/'cases'/f'{rid}-{arm}';r=receipt(spec,arm)
        s=previous.stage_witness(spec,arm,r)
        events=read(case/'events.json')['frames'];ids=D['primary_frame_ids']
        assert (case/'station.json').is_file() and (case/'finished.txt').is_file()
        stream=read(case/'row-events.json')
        assert len(stream)==72 and all(len(v)==6 for v in stream.values())
        for i,marks in stream.items():
            for m in marks:
                assert m['observed_sim']>=m['sim_end']-1e-10 and m['kick']<=m['begin']<=m['adc']+1e-8
        with np.load(case/'vision/frames.npz') as z:
            assert z['raw'].shape==z['enhanced'].shape==(72,216,384,3)
            for k,i in enumerate(ids):
                x=r['frames'][i];entry=events[i]
                frames.append(dict(start=rid,frame_id=i,center_s=x['center_s'],first_row_start_s=x['first_row_s'],last_row_end_s=x['last_row_s'],exposure_ms=int(z['ms'][i]),rgb_ready_ms=x['ready_ms'],consumed_tick=x['consumed_tick'],physical_applied_s=x['physical_applied_s'],motor_applied_ms=x['applied_ms'],timely_33=int(x['applied_ms'] is not None and x['applied_ms']<=1000/30+1e-6),marker=x['marker'],final_rgb_sha=x['rgb_sha'],joint_target_sha=x['target_sha'],pre_packets=len(entry['pre_packets']),post_packets=len(entry['post_packets'])))
        actual=[r['frames'][i] for i in ids]
        cases[rid]=dict(assigned=r['assigned'],selected=r['selected'],marker=r['markers'],timely_33=sum(x['applied_ms'] is not None and x['applied_ms']<=1000/30+1.e-6 for x in actual),
            time=r['p95'],sensor=r['sensor'],engineering=r['engineering'],fps=r['fps'],rtf=r['rtf'],debt95=r['debt95'],terminal_debt=r['terminal_debt'],period95=r['period95'],min_height=r['min_height'],max_tilt=r['max_tilt'],height_tilt_ok=r['stability'],resets=r['resets'],exposure=s['exposure'],predictions_verified=s['predictions_verified'],pre_on_time=s['pre_on_time'])
        index[rid]={}
        for rel in ['vision/adc14.npy','vision/frames.npz','vision/warp.npy','vision/motor-rgb.npz','actors.npz','received.npz','events.json','row-events.json','physical-target.npz','physics/trajectory.npz','physics/metadata.json','wall-clock.npz','station.json']:
            path=case/rel
            with path.open('rb') as f:sha=hashlib.file_digest(f,'sha256').hexdigest()
            index[rid][rel]=dict(path=str(path.relative_to(H)),size=path.stat().st_size,sha256=sha)
    for c in cases.values():c['timely_33']=int(c['timely_33'])
    save(H/'native-cases.json',cases);save(H/'bytes-index.json',index)
    with (H/'native-frame-receipts.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=frames[0]);w.writeheader();w.writerows(frames)
    assert len(cases)==12 and len(frames)==720
if __name__=='__main__':main()
