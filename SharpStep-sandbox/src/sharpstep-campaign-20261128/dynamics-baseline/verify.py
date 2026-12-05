"""Independently check all family aggregates and the executable standard-library yaw correction."""
import csv
import json
from pathlib import Path
import numpy as np
from dynamics import HERE,CAMP,motion,first_order,pack_inputs
from yaw_preview import yaw_correction,GAIN,TAU_S,DELAY_S

def main():
    forecast=CAMP/"forecast-confirm"
    study=motion.read(forecast/"design.json")
    pars=motion.read(HERE/"development.json")
    assert (GAIN,TAU_S,DELAY_S)==(pars["gain"],pars["tau"],pars["lag"])
    maximum=0.
    count=0
    for spec in study["clips"]:
        folder=forecast/"physical"/spec["clip_id"]
        d=motion.load_streams(folder/"physics/trajectory.npz",0)
        obs=motion.packet(folder)
        cmd=obs["packet"]
        center=(np.array([spec["first_frame"],spec["first_frame"]+1])+.5)/30
        for phase in ("pre","close"):
            cut=motion.cutoffs(center,phase)
            yaw=motion.features(d,center,cut,"fast")[2]
            for rec in (obs,{**obs,"sim_s":cut.max()+1.}):
                ref=first_order(pack_inputs(center,cut,yaw,rec),DELAY_S,TAU_S)*GAIN
                out=[yaw_correction(t,k,w,rec["sim_s"],cmd["apply_sim_s"],cmd["end_sim_s"],cmd["yaw_rad_s"])
                     for t,k,w in zip(center,cut,yaw)]
                maximum=max(maximum,np.max(abs(ref-out)))
                count+=len(out)
    assert maximum<1e-8 and count==432
    computed=[]
    ref=json.loads((HERE/"results.json").read_text())["pre"]["all"]["w2_mse"]["contrasts"]["sensor_fopdt-vs-sensor"]
    for p in sorted((HERE/"families").glob("*.csv")):
        with p.open() as f:rows=[r for r in csv.DictReader(f) if r["phase"]=="pre"]
        def rmse(m):
            a=[float(r["w2_mse"]) for r in rows if r["method"]==m]
            assert len(a)==6
            return (sum(a)/len(a))**.5
        computed.append(rmse("sensor")-rmse("sensor_fopdt"))
    np.testing.assert_allclose(computed,ref["family_differences"],atol=1e-12,rtol=0)
    result=dict(standalone_numerical_checks=count,maximum_radian_difference=float(maximum),checked_families=len(computed),
                mean_gain=ref["mean"],ci95=ref["ci95"])
    (HERE/"verification.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":main()
