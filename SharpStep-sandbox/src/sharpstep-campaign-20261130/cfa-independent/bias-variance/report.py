from pathlib import Path
import json
import time
import numpy as np
HERE=Path(__file__).resolve().parent
def aggregate():
    units=[]
    for q in json.loads((HERE.parent/'design.json').read_text())['clips']:
        k=q['clip_id'];ws=json.loads((HERE.parent/'images'/k/'complete.json').read_text())['windows']
        if not ws:continue
        obs=[]
        for start in ws:
            path=HERE/'scores'/k/f'{start}.json'
            while not path.is_file():time.sleep(2)
            obs.append(json.loads(path.read_text())['results'])
        units.append(obs)
    return units
def summary(v,w):
    return dict(mean=v.mean(0).tolist(),ci=np.quantile(w@v,[.025,.975],axis=0).T.tolist())
def main():
    units=aggregate();n=len(units);w=np.random.default_rng(57641).multinomial(n,[1/n]*n,12000)/n
    result={}
    for l in ('50','200','1000'):
        section={}
        for channel in ('Y','R-G','B-G'):
            absolute={};aall={};bb={}
            for arm in units[0][0][l]:
                rows=[];bands=[]
                for windows in units:
                    vals=[u[l][arm][channel] for u in windows]
                    rows.append(np.mean([[v[k] for k in ('total','bias','noise','dc_error')] for v in vals],0))
                    bands.append(np.mean([v['bands'] for v in vals],0))
                a=np.stack(rows);b=np.stack(bands);aall[arm]=a;bb[arm]=b
                avg=b.mean(0);assert np.max(abs(a[:,0]-a[:,1]-a[:,2]))<.001
                gain=avg[:,4]/avg[:,3]
                absolute[arm]=dict(full=summary(a,w),bands=avg.tolist(),contrast_transfer=gain.tolist(),
                    spectral_coherence=(avg[:,4]**2/(avg[:,3]*avg[:,5])).tolist())
            pairs={}
            for cand,ref in [('cfa','raw12_detail'),('cfa','spatial'),('cfa','prior'),('raw12_detail','raw12_mhc'),('spatial','raw12_plane_photon')]:
                aa=aall[ref]-aall[cand];b=bb[ref]-bb[cand]
                pairs[cand+'_vs_'+ref]=dict(full_reduction=summary(aa,w),band_reductions=[summary(b[:,i,:3],w) for i in range(5)])
            section[channel]=dict(absolute=absolute,pairs=pairs)
        result[l]=section
    (HERE/'results.json').write_text(json.dumps(dict(route_count=n,full_fields=['mse','bias2','variance','signed_dc'],band_fields=['mse','bias2','variance','target_power','cross_to_target','output_power'],
        bands_cycles_per_pixel=[0,.08,.20,.35,.50,1],results=result),indent=1,allow_nan=False)+'\n')
if __name__=='__main__':main()
