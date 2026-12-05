"""Verify per-lock native input receipts and recover ridge features with the original implementation."""
import ast
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
src=ROOT.parent/"north-star-original-pre-blur-v1/study.py"
part=next(x for x in ast.parse(src.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=="features")
ns={"np":np};exec(compile(ast.Module(body=[part],type_ignores=[]),str(src),"exec"),ns)
features=ns["features"]
def verify(case,arm,ev,records):
    p=case/"motion-arrivals.npz"
    if arm not in ("S","F"):
        assert not p.exists() and all(x["motion"] is None and x["motion_bit"] is None for x in ev["chosen"].values())
        return []
    a=np.load(case/"actual-actions.npz");z=np.load(case/"physics/trajectory.npz");src=np.load(p)
    widths={"imu":6,"joints":24,"feet":4,"B":3,"J":12};fields=[*widths][:3 if arm=="S" else 5]
    index={"imu":"imu","joints":"joints","feet":"contacts_n","B":"command_body_3","J":"processed_joint_targets_12"}
    vectors={}
    for n in fields:
        motor=n in ("B","J");ts=a["applied_s"] if motor else z["time_s"]; vals=a[index[n]] if motor else z[index[n]][0];h=src[n+"_received_host"]
        np.testing.assert_array_equal(ts,src[n+"_native"]);np.testing.assert_array_equal(vals,src[n+"_value"])
        assert np.all(np.diff(ts)>0) and np.all(np.diff(h)>0)
        if motor:assert np.all(h>=a["applied_host_monotonic_s"])
        vectors[n]=(ts,vals,h)
    with np.load(ROOT.parent/"north-star-variable-light-command-optics-v1/weights.npz") as w:
        avg,scale,co,mu=[w[f"{arm}_{i}"] for i in range(4)]
    rows=[]
    for idx in range(len(records)):
        pc=ev["chosen"][str(idx)];cut=pc["cutoff_s"];host=pc["policy_started_host_s"]
        if pc["motion"] is None:
            assert idx<2 or pc["input_reason"]=="source_unavailable";continue
        proof=pc["motion"];vec=[];all_vec=[];skips=0;native_marg=[];wall_marg=[]
        for n in fields:
            t,v,h=vectors[n];rows_seen=proof["counts"][n]
            count=int(np.searchsorted(h,host,side="right"));assert count==rows_seen
            ids=[int(np.searchsorted(t[:count],cut-lag,side="right"))-1 for lag in (0,.020,.060,.120)]
            assert ids==proof["indices"][n]
            for k in ids:
                if k>=0:native_marg.append(float((cut-t[k])*1000));wall_marg.append(float((host-h[k])*1000))
            full=[int(np.searchsorted(t,cut-lag,side="right"))-1 for lag in (0,.020,.060,.120)]
            skips+=sum(a!=b for a,b in zip(full,ids))
            vec.append(features(t[:count],v[:count],np.array([cut])))
            all_vec.append(features(t,v,np.array([cut])))
        def predict(vs):return float(np.maximum(0,np.expm1(((np.column_stack(vs)-avg)/scale@co+mu)[0])))
        pred=predict(vec);full_pred=predict(all_vec)
        np.testing.assert_allclose(pred,proof["prediction"],atol=5e-10,rtol=1e-10)
        assert (pred>=1.9910740651307515)==pc["motion_bit"]
        rows.append(dict(i=idx,actual=pred,idealized=full_pred,native_only_would_read_more=skips,
                         changed_bit=(pred>=1.9910740651307515)!=(full_pred>=1.9910740651307515),
                         min_native_ms=min(native_marg),min_host_ms=min(wall_marg)))
    return rows
