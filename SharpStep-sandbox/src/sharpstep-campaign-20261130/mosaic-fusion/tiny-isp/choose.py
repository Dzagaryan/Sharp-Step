import csv,json
import numpy as np
from layout import *
def select():
    raw=list(csv.DictReader((D/'development.csv').open()));out={}
    for l,ms in LEVELS:
        d={}
        for m in VARIANTS:
            r=[v for v in raw if int(v['light'])==l and v['mode']==m]
            last=[v for v in r if v['i']=='11']
            groups={(v['key'],v['start']) for v in r}
            d[m]=dict(psnr=np.mean([float(v['own_db']) for v in r]),epe=np.mean([float(v['own_epe']) for v in last]),both_epe=np.mean([float(v['buf_epe']) for v in last]),
                      ret=np.mean([all(v['own_ret']=='True' for v in r if (v['key'],v['start'])==g) for g in groups]),
                      fresh=np.mean([v['fresh']=='True' for v in r]),isp_ms=np.percentile([float(v['isp_ms']) for v in r],[50,95,99]).tolist(),
                      coord_ms=np.percentile([float(v['coord_ms']) for v in r],[50,95,99]).tolist())
        def pick(names):
            opt=max(d[m]['psnr'] for m in names)
            group=[m for m in names if d[m]['psnr']>=opt-.10]
            f=max(d[m]['fresh'] for m in group)
            return min((m for m in group if d[m]['fresh']>=f-.02),key=lambda m:(d[m]['epe'],-d[m]['ret'],-d[m]['psnr']))
        cl=pick(VARIANTS[:3]);cand=pick(VARIANTS[3:]);c=d[cl];r=d[cand]
        db=r['psnr']-c['psnr'];de=c['epe']-r['epe'];ret=r['ret']-c['ret'];fresh=r['fresh']-c['fresh']
        gate=bool(db>=-.10 and fresh>=-.02 and (de>=.010 or ret>=.03 or (db>=.20 and de>=-.020 and ret>=-.05)))
        out[l]=dict(best_classical=cl,candidate=cand,gate=gate,gain_db=db,reduction_epe=de,ret_delta=ret,fresh_delta=fresh,all=d)
    (D/'selection.json').write_text(json.dumps(out,indent=1)+'\n')
    print({k:{a:b for a,b in v.items() if a!='all'} for k,v in out.items()})
if __name__=='__main__':select()
