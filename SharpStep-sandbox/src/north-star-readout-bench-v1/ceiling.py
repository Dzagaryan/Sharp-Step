"""First-order single-stage ceilings from unmodified full traces of the sampled trials."""
import json
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
groups={}
for name,run,mask,n in [
    ("new_S0","north-star-phase-edge-transfer-v1","*-S0-stop",12),
    ("early_Pm6","north-star-early-phase-live-v1","*-Pm6-stop",2)]:
    paths=sorted((HERE.parent/run/"cases").glob(mask))
    assert len(paths)==n
    parts=[]
    for p in paths:
        with np.load(p/"vision/exposure-clock.npz") as clock, np.load(p/"wall-clock.npz") as wall:
            begin=wall["observed_host_monotonic_s"][np.searchsorted(wall["native_time_s"],clock["capture_complete_native_s"]-1e-9)]
            camera=json.loads((p/"vision/camera.json").read_text())
            linear=np.array([r["linear_ready_wall_monotonic_s"] for r in camera["frames"]])
            stamps=np.array([begin,linear,clock["raw_ready_host_s"], clock["enhanced_ready_host_s"], clock["published_host_s"]])
            assert stamps.shape==(5,102)
            stage=np.diff(stamps,axis=0)*1000
            assert np.all(stage>=0)
            parts.append(stage)
    x=np.concatenate(parts,axis=1)
    total=x.sum(axis=0)
    def metrics(data):
        p50,p95=np.percentile(data,[50,95],method="inverted_cdf")
        return dict(n=len(data),p50_ms=p50,p95_ms=p95,within_6ms=int(np.sum(data<=6)))
    groups[name]={k:metrics(v) for k,v in {
       "measured":total,"free_restore":total-x[2],"free_linear_integral":total-x[0],
       "free_noise":total-x[1],"free_linear_and_noise":x[2]+x[3]}.items()}
(HERE/"ceiling.json").write_text(json.dumps(groups,indent=2,allow_nan=False)+"\n")
