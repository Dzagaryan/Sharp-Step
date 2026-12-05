"""Normal-approximation route-level planning from the old 10-route VAL only."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import norm

HERE=Path(__file__).resolve().parent
def main():
    v=json.loads((HERE.parent/'validation-evaluation.json').read_text())
    methods=v['methods']
    routes=list(methods['correct']['all']['route'])
    dif=np.array([np.array(methods['correct']['all']['route'][r])-methods['teacher']['all']['route'][r] for r in routes])
    estimates=[(text,d.mean(),d.std(ddof=1),-.10) for text,d in zip(['mean','pooled'],dif.T)]
    rows=v['rows'];sse=np.array([[sum(f['mse'][name] for f in rows if f['strong'] and f['route']==r)
        for name in ('correct','inverse')] for r in routes])
    ratio=sse[:,0].sum()/sse[:,1].sum()
    sd=((sse[:,0]-ratio*sse[:,1])/sse[:,1].mean()).std(ddof=1)
    estimates.extend([('strong_positive',1-ratio,sd,0.),('strong_point13',1-ratio,sd,.13)])
    report={}
    for name,effect,sd,margin in estimates:
        z=0 if name=='strong_point13' else norm.ppf(1-.0175)
        report[name]=dict(point=effect,route_sd=sd,margin=margin,
           nominal_samples={str(p):int(np.ceil(((z+norm.ppf(p))*sd/(effect-margin))**2)) for p in (.8,.9,.95)},
           n360_power_at_sd_multipliers={str(f):float(norm.cdf((effect-margin)*np.sqrt(360)/(f*sd)-z))
                                          for f in (1,1.25,1.5)})
    (HERE/'power.json').write_text(json.dumps(report,indent=1)+'\n')
if __name__=='__main__':main()
