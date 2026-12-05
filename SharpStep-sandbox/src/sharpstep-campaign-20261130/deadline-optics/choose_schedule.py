"""Freeze the fixed and phase-dependent camera settings using development data."""
from pathlib import Path
from collections import defaultdict
import json
import numpy as np
HERE=Path(__file__).resolve().parent
def main():
    records=[json.loads(p.read_text()) for p in sorted((HERE/"dev").glob("*/*.json"))]
    assert len(records)==4*2*2*2*12,len(records)
    result={}
    for l in (50,200):
        result[l]={}
        for adc in (2,14):
            data=[v for v in records if v["job"][3:5]==[l,adc]]
            summary={}
            for phase in (-1,0,1,2):
                buf=defaultdict(list)
                for v in data:
                    arm=v["job"][-1]
                    for f in v["frames"]:
                        if phase>=0 and f["phase"]!=phase:
                            continue
                        hit=f["first"] is not None and f["first"]-f["center"]<=1e9/30
                        # An empty receiving buffer contributes no usable image.
                        buf[arm].append([hit,f["delivered"][0] if f["delivered"] else 0.,f["selected"]>=0])
                summary[phase]={a:np.mean(vals,axis=0).tolist() for a,vals in buf.items()}
            def best(phase,photon):
                options={a:v for a,v in summary[phase].items() if not photon or a.endswith("photon")}
                eligible={a:v for a,v in options.items() if v[0]>=.95}
                if not eligible:
                    maximum=max(v[0] for v in options.values())
                    eligible={a:v for a,v in options.items() if v[0]==maximum}
                return max(eligible,key=lambda a:(eligible[a][1],eligible[a][0],a))
            result[l][adc]=dict(best_fixed=best(-1,False),best_photon=best(-1,True),
                phase=dict(by_phase={k:best(k,False) for k in (0,1,2)}),
                phase_photon=dict(by_phase={k:best(k,True) for k in (0,1,2)}),development=summary)
    (HERE/"schedule.json").write_text(json.dumps(result,indent=1)+"\n")
if __name__=="__main__":
    main()
