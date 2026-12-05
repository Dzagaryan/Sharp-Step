"""Join independently rendered physical images by (route, arm, frame_id) and compare both PSNRs."""
import argparse
import importlib.util
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
P=H.parent/'north-star-native-full-proprioception-optics-v1'
s=importlib.util.spec_from_file_location("independent_optical_rerender",P/"score.py");checker=importlib.util.module_from_spec(s);s.loader.exec_module(checker)
def run(out):
    d=json.loads((H/"design.json").read_text())
    data={};arms={}
    for rid,arm in d["assignments"]:
        native=json.loads((out/"scores"/(rid+"-"+arm+".json")).read_text())["frames"]
        expected=checker.load(rid,arm)["geom"]["photo"]["post"]
        assert sorted(x["i"] for x in native)==list(range(72))
        h={}
        for full,width in (("full","full"),("crop","crop8")):
            field=expected[width];v=np.array([field[x["i"]] for x in native]);y=np.array([x[full] for x in native])
            np.testing.assert_allclose(y,v,rtol=0,atol=1e-10)
            h[width]=dict(max_abs_db=float(np.max(abs(v-y))),per_frame_delta_db=(v-y).tolist(),
                          first60=float(y[:60].mean()),tail12=float(y[60:].mean()),all72=float(y.mean()))
            independent=json.loads((P/(rid+'.json')).read_text())['photo'][arm]
            np.testing.assert_allclose([np.mean(v[:60]),np.mean(v[60:])],[independent['primary'][width],independent['tail'][width]],rtol=0,atol=1e-10)
        data[rid+'-'+arm]=h
    for arm in d["arms"]:
        tmp=[data[s["clip_id"]+"-"+arm] for s in d["clips"]]
        arms[arm]={band:{k:float(np.mean([row[k][band] for row in tmp])) for k in ("full","crop8")} for band in ("first60","tail12","all72")}
    result=dict(compared_frame_ids=72*len(data),per_frame_db_pairs=144*len(data),maximum_abs_difference_db=max(v[k]['max_abs_db'] for v in data.values() for k in ("full","crop8")),arms=arms,rows=data)
    (out/"psnr-crosscheck.json").write_text(json.dumps(result,indent=2)+'\n')
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=H);run(p.parse_args().out)
