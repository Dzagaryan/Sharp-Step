from pathlib import Path
import json,statistics
import numpy as np
from scipy.stats import t as student

root=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text())
def write(p,d):p.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def dist(rows):
    x=np.asarray(rows,dtype=float);n=len(x)
    if not n:return dict(n=0)
    mu=float(x.mean());sd=float(x.std(ddof=1)) if n>1 else None
    lower=float(mu-student.ppf(.95,n-1)*sd/np.sqrt(n)) if n>1 else None
    return dict(n=n,mean=mu,sd=sd,median=float(np.median(x)),min=float(x.min()),max=float(x.max()),
                lower_95_one_sided=lower,positive=int((x>0).sum()),at_least_020=int((x>=.02).sum()),
                mean_at_least_020=mu>=.02,lower_at_least_020=lower is not None and lower>=.02,values=x.tolist())
def main():
    rows=[load(p) for p in sorted((root/'scores').glob('*.json'))]
    assert len(rows)==36
    routes=sorted({r['route'] for r in rows});arms=tuple(rows[0]['windows']['36']['photo'])
    result={'routes':routes,'cases':len(rows),'unique_registered_frames':sum(r['verified_integrated_noisy_and_photon'] for r in rows),'windows':{}}
    for start in ['30','36']:
        wins={q:{} for q in ('original','visible','grid')};photo={}
        for method in arms:
            photo[method]={}
            for region in ('full','crop8'):
                mses=[r['windows'][start]['photo'][method][region]['mse'] for r in rows]
                photo[method][region]=dict(mean_per_sequence_psnr_db=float(np.mean([10*np.log10(255**2/v) for v in mses])) if all(mses) else None,
                   pooled_all_pixels_psnr_db=float(10*np.log10(255**2/np.mean(mses))) if np.mean(mses)>0 else None,
                   exact_frames=sum(r['windows'][start]['photo'][method][region]['exact_frames'] for r in rows))
        for support,table in wins.items():
            cell=lambda r:r['windows'][start]['support'][support]
            methods={}
            for arm in arms:
                values={r['route']+'-'+r['branch']:cell(r)['methods'].get(arm,{}).get('epe_px192') for r in rows}
                groups={cid:[values[cid+'-'+b] for b in ('positive','negative','hold')] for cid in routes}
                complete=[cid for cid,g in groups.items() if all(v is not None for v in g)]
                methods[arm]=dict(route_scores={cid:float(np.mean(groups[cid])) for cid in complete},epe_equal_seed=float(np.mean([np.mean(groups[cid]) for cid in complete])) if complete else None,
                                  eligible=sum(cell(r)['eligible'] for r in rows),retained=sum(cell(r)['methods'].get(arm,{}).get('retained',0) for r in rows))
            table['methods']=methods
            table['support_counts']={k:sum(cell(r)[k] for r in rows) for k in ('detected','visible','eligible')}
            table['paired']={}
            for base in ('raw','photon'):
                contrasts={}
                for arm in arms:
                    bc=methods[base]['route_scores'];mc=methods[arm]['route_scores'];ids=[c for c in routes if c in bc and c in mc]
                    by={}
                    for branch in ('positive','negative','hold'):
                        m=[cell(r)['methods'] for r in rows if r['branch']==branch and cell(r)['eligible']]
                        by[branch]=dist([c[base]['epe_px192']-c[arm]['epe_px192'] for c in m])
                    contrasts[arm]=dict(by_seed=dist([bc[c]-mc[c] for c in ids]),by_branch=by,complete_routes=ids)
                table['paired'][base]=contrasts
        result['windows'][start]=dict(support=wins,photo=photo)
    write(root/'result.json',result)
if __name__=='__main__':main()
