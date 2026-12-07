"""Cross-check exterior interventions against the separately executed native restoration benchmarks."""
import numpy as np
from convergence_validation import load_frames
from exterior_camera import ROOT
from selection import digest
from shutter_visibility import rows
from study_data import HERE, save_json


def verify():
    dest=ROOT/"restored-frames.csv"
    checks=(("learned_full","validation/free_edge-full.csv"),("learned_full","interventions/free_edge12.csv"),
            ("reflect_full","interventions/static_reflect12.csv"))
    files=[HERE/"outer-field"/path for _,path in checks]
    if not dest.is_file() or not all(p.is_file() for p in files):
        return
    trial=rows(dest)
    audit={}
    for (column,_),file in zip(checks,files,strict=True):
        expected=load_frames(file)
        actual={(r["family"],r["route"],r["frame"]):float(r[column]) for r in trial}
        if len(actual)!=1155 or expected.keys()!=actual.keys():raise ValueError(file)
        delta=np.array([actual[key]-value for key,value in expected.items()])
        # Native rounded-image MSE may differ when kernels run with a different batch shape.
        # Compare absolute per-frame and mean discrepancies, in units of linear RGB8 squared.
        if np.max(np.abs(delta))>.02 or np.mean(np.abs(delta))>.0005:
            raise ValueError((file,np.max(np.abs(delta)),np.mean(np.abs(delta))))
        audit[str(file.relative_to(HERE))]=dict(source_sha256=digest(file),frames=len(delta),
                    max_abs_delta_mse=float(np.max(np.abs(delta))),mean_abs_delta_mse=float(np.mean(np.abs(delta))))
    save_json(ROOT/"native-replay.json",dict(candidate_sha256=digest(dest),checks=audit))


if __name__=="__main__":verify()
