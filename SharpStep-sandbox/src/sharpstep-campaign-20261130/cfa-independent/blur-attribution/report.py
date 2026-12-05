from pathlib import Path
import json
import numpy as np


HERE = Path(__file__).resolve().parent
STATES = ('motion_noisy','still_noisy','motion_clean','still_clean')


def intervals(v):
    x=np.array(v); x=x[np.isfinite(x)]
    w=np.random.default_rng(8645213).multinomial(len(x),np.full(len(x),1/len(x)),16000)/len(x)
    return dict(mean=float(x.mean()),ci=np.quantile(w@x,[.025,.975]).tolist(),n=len(x),positive=int((x>0).sum()))


def combine(table,field):
    return sum(t[field] for t in table)/sum(t['n'] for t in table)


def psnr(mse):
    return 10*np.log10(255**2/mse)


def report():
    data={}
    for i in range(1,31):
        p=HERE/'scores'/f'{i:04}'
        windows=[json.loads((p/f'{s}.json').read_text()) for s in (38,98)]
        for l in ('50','200','1000'):
            tables=[v[l] for v in windows]
            optical=combine([v['optical'] for v in tables],'to_sharp')
            for arm in tables[0][STATES[0]]:
                e={s:combine([v[s][arm] for v in tables],'to_sharp') for s in STATES}
                b={s:combine([v[s][arm] for v in tables],'to_exposed') for s in STATES}
                rec=combine([v['motion_noisy'][arm] for v in tables],'recovered_direction')
                bn,sn,bc,sc=[e[s] for s in STATES]
                blur=.5*((bn-sn)+(bc-sc))
                noise=.5*((bn-bc)+(sn-sc))
                assert abs(blur+noise+sc-bn)<1e-8
                vals=dict(mse_motion_noisy=bn,mse_still_noisy=sn,mse_motion_clean=bc,mse_still_clean=sc,
                          psnr_motion_noisy=psnr(bn),psnr_still_noisy=psnr(sn),psnr_motion_clean=psnr(bc),psnr_still_clean=psnr(sc),
                          mse_blur_allocation=blur,mse_noise_allocation=noise,mse_interaction=bn-sn-bc+sc,
                          gain_stabilizing_noisy_db=psnr(sn)-psnr(bn),gain_stabilizing_clean_db=psnr(sc)-psnr(bc),
                          gain_removing_noise_at_motion_db=psnr(bc)-psnr(bn),gain_removing_noise_at_still_db=psnr(sc)-psnr(sn),
                          optical_displacement_mse=optical,noisy_mse_to_exposed=b['motion_noisy'],
                          projection_along_correction=rec/optical if optical>0 else np.nan)
                data.setdefault((l,arm),{})[i]=vals
    levels={}
    for l in ('50','200','1000'):
        methods={}
        for light,arm in data:
            if l!=light:
                continue
            rows=list(data[l,arm].values())
            methods[arm]={k:intervals([r[k] for r in rows]) for k in rows[0]}
        comparisons={}
        for baseline in ('raw12_mhc','raw12_detail','spatial','bm','tiny'):
            if (l,baseline) not in data:
                continue
            group={}
            for route,ref in data[l,baseline].items():
                net=data[l,'compact'][route]
                gains={s:net['psnr_'+s]-ref['psnr_'+s] for s in STATES}
                gains['extra_advantage_when_motion_noisy']=gains['motion_noisy']-gains['still_noisy']
                gains['extra_advantage_when_motion_clean']=gains['motion_clean']-gains['still_clean']
                for k,v in gains.items():
                    group.setdefault(k,[]).append(v)
            comparisons[baseline]={k:intervals(v) for k,v in group.items()}
        levels[l]=dict(methods=methods,compact_advantage=comparisons)
    output=dict(worlds=30,bm_worlds=15,windows=60,levels=levels,
                unit='full linear RGB8, within-world pooled squared error then equal weight to worlds')
    (HERE/'results.json').write_text(json.dumps(output,indent=1,allow_nan=False)+'\n')

if __name__=='__main__':
    report()
