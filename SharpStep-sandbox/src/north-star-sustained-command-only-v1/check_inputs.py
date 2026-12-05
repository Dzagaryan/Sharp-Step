"""Rebuild the B/A predictions without reading any measured channel."""
from pathlib import Path
import sys
import tempfile
from score import ROOT,SRC,read,store,MODES,FAMILIES,scheduler
import numpy as np
from photon_servo import PhotonServo
from evaluate import errors,truth


def main():
    audits={}
    for spec in read(SRC/"design.json")["clips"]:
        clip=spec["clip_id"]
        origin=SRC/"cases"/f"{clip}-motion_c-photon_c"/"physics/trajectory.npz"
        report=read(ROOT/f"{clip}.json")
        n=900
        center=(np.arange(n)+.5)/30
        lock=np.floor((center-.020)*200+1e-8)/200
        # This audited reader retrieves exactly six arrays; the separate evaluator handles ground truth.
        with np.load(origin) as z:
            streams={}
            for name,values,timestamps in (("cmd","body_command_m_s_rad_s","body_command"),("target","joint_target_issued_rad","joint_target")):
                times=z[timestamps+"_issued_s"]
                arr=z[timestamps+"_available_s"]
                valid=arr>=-1e-9
                streams[name]=(times[valid],arr[valid],z[values][0,valid])
        with np.load(origin) as z:
            gold=truth(z,0,center)
        with tempfile.TemporaryDirectory() as td:
            phot=PhotonServo(td,spec["scene_seed"],"sensor",n,capture="fixed8",restoration="photon_c",light=1000)
            for f in FAMILIES:
                for mode in ("A","B"):
                    key=f+"_"+mode
                    rows=report["per_frame_records"][key]
                    with np.load(ROOT/f"{f}-{mode}.npz") as z:
                        mean,scale,w,bias=(z[k] for k in ("mean","scale","weights","intercept"))
                    pred=np.zeros_like(gold,dtype="f4")
                    for i,r in enumerate(rows):
                        blocks=[]
                        for name,lags in (("cmd",[0,.04,.10,.20]),("target",[0,.02,.04,.08,.12])):
                            if name=="target" and mode=="B":
                                continue
                            ts,arr,vals=streams[name]
                            # Discard every future record and the same-tick event issued after programming.
                            prefix=arr<r["dispatch_tick_s"]-1e-10
                            av=arr[prefix]
                            ix=np.searchsorted(av,lock[i]-np.array(lags)+1e-12,side="right")-1
                            if np.any(ix<0):
                                blocks=[]
                                break
                            picked=vals[prefix][ix]
                            blocks.extend((picked.ravel(),lock[i]-np.array(lags)-ts[prefix][ix],np.diff(picked,axis=0).ravel()))
                        assert bool(blocks)==r["history_valid"]
                        if blocks:
                            pred[i]=(((np.concatenate(blocks)-mean)/scale)@w+bias).reshape(5,6)
                        assert scheduler(phot,pred[i],bool(blocks))==r["exposure_ms"]
                    metrics=errors(pred,gold)
                    observed=2*metrics["proj_rmse_px_1.0m"]
                    expected=report["geometric_errors"][key]["projection_rmse_px_native_at_1m"]
                    assert abs(expected-observed)<1e-7,(clip,key,expected,observed)
                    audits[clip+"/"+key]=dict(truncated_input_decisions=n,abs_1m_projection_difference=abs(expected-observed))
    store(ROOT/"command-prefix-audit.json", audits)


if __name__=="__main__":
    main()
