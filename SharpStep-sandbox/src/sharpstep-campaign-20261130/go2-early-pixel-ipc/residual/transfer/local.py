from pathlib import Path
import numpy as np,tarfile,sys,json,sqlite3
OUT=Path(__file__).resolve().parent;P=OUT.parents[4]
sys.path[:0]=[str(P),str(P/'cache/grandtour-cadence/python')]
from grandtour_read import zarr_array
def load(a,k):return zarr_array(a,k)
def main():
 c=P/'cache';act=next((c/'grandtour-exposure').glob('*/*actuator.tar'));camp=act.parent.name
 with tarfile.open(act) as t:
  prefix='anymal_state_actuator/';ts=load(t,prefix+'timestamp')
  q=np.stack([load(t,prefix+f'{i:02d}_command_position') for i in range(12)],axis=1)
  measured=np.stack([load(t,prefix+f'{i:02d}_state_joint_position') for i in range(12)],axis=1)
  modes=np.stack([load(t,prefix+f'{i:02d}_command_mode') for i in range(12)],axis=1)
  names=[n for n in t.getnames() if n.endswith('/.zarray')]
 with tarfile.open(act.parent/'hdr_front.tar') as f:cam=load(f,'hdr_front/timestamp')
 with tarfile.open(act.parent/'hdr_frames.tar') as f:ids=[int(n.split('/')[-1][:-5]) for n in f.getnames() if n.endswith('.jpeg')]
 ids=sorted(ids);ccd=cam[ids];part=(ts>=ccd[0])&(ts<=ccd[-1]);x=q[part];mm=modes[part];t=ts[part]
 report=dict(archive=act.name,mission=camp,n=len(ts),all_position_span=np.ptp(q,axis=0).tolist(),n_command_changed=int(np.any(np.diff(q,axis=0)!=0,axis=1).sum()),local_jpeg_frames=len(ids),image_times_p50_ms=float(np.median(np.diff(ccd))*1000),cached_img_s=float(ccd[-1]-ccd[0]),within_cached_images=dict(samples=int(part.sum()),span=np.ptp(x,axis=0).tolist(),dt_ms=float(np.median(np.diff(t))*1000),changes=int(np.any(np.diff(x,axis=0)!=0,axis=1).sum()),q_minus_meas=np.median(np.abs(x-measured[part]),axis=0).tolist(),mode_values_counts=[v.tolist() for v in np.unique(mm,return_counts=True)]),available_command_fields=[n.split('/')[1] for n in names if '/00_command_' in n],n_actuator_archives=len(list((c/'grandtour-exposure').glob('*/*actuator.tar'))))
 jeplo={}
 for f in (c/'jeplo').glob('*/rosbag.db3'):
  con=sqlite3.connect(f'file:{f}?mode=ro',uri=True);jeplo[f.parent.name]=con.execute('select name,type from topics').fetchall();con.close()
 long=c/'octosense/long';files={f.name:f.stat().st_size for f in long.iterdir()}
 oldq=json.loads((P/'octosense_replay_protocol.json').read_text())
 source=json.loads((c/'octosense/holdout-channels/provenance.json').read_text())
 out=dict(grandtour=report,jeplo=jeplo,octosense_long=dict(files=files,expected_hdf_bytes=oldq['holdout']['data_h5_bytes'],source=source))
 (OUT/'local.json').write_text(json.dumps(out,indent=2)+'\n');print(report)
if __name__=='__main__':main()
