from pathlib import Path
import json,subprocess
from concurrent.futures import ThreadPoolExecutor
P=Path(__file__).resolve().parents[3];H=Path(__file__).resolve().parent
def main():
 spec=json.loads((P/'grandtour_exposure_protocol.json').read_text());data={**spec['train'],**spec['holdout']};cache=P/'cache/grandtour-exposure'
 def one(item):
    date,name=item;u=f"https://huggingface.co/datasets/leggedrobotics/grand_tour_dataset/resolve/{spec['data_revision']}/{date}/data/anymal_state_actuator.tar"
    f=cache/date/'anymal_state_actuator.tar';rc=subprocess.run(['curl','-sSIL','--connect-timeout','4','--max-time','7',u],capture_output=True,text=True)
    return date,dict(site=name,jpeg=(cache/date/'hdr_frames.tar').is_file(),stim=(cache/date/'stim320_imu.tar').is_file(),state=(cache/date/'anymal_state_state_estimator.tar').is_file(),actuator=f.is_file(),local_actuator_bytes=f.stat().st_size if f.exists() else None,release_url=u,head_status=rc.returncode,head_detail=rc.stderr.strip()[:240],planned_holdout=name!='CYN-2')
 with ThreadPoolExecutor(4) as q:results=dict(q.map(one,data.items()))
 out=dict(missions=results,pinned_revision=spec['data_revision'],local_actuator_archives=list(map(str,cache.glob('*/*actuator.tar'))))
 (H/'inventory.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
