import hashlib,json,sys
from pathlib import Path
import numpy as np
from scipy import stats
H=Path(__file__).resolve().parent
MODES=['B','N','Q','U','T']
def rd(p):return json.loads(p.read_text())
def wr(p,a):p.write_text(json.dumps(a,sort_keys=True,indent=1,allow_nan=False)+'\n')
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def num(x):return float(np.mean(x))
def summarize(files,method):
    out=[]
    for path in sorted(files):
        x=rd(path);options=x['candidates'];index=x['choice'].get(method)
        if method=='O':index=min(range(len(options)),key=lambda k:(-options[k]['act']['correct'],options[k]['act']['penalty'],k))
        cand=options[index];base=options[x['choice']['B']]
        delta=np.abs(np.subtract(cand['angles_deg'],base['angles_deg']))
        assert delta[0]<=1.0000001 and delta[1]<=4.0000001
        out.append(dict(route=x['route'],**cand,n_local=len(options),delta_yaw=float(delta[0]),delta_pitch=float(delta[1]),
                        target_yaw=float(cand['angles_deg'][0]),target_pitch=float(cand['angles_deg'][1])))
    return dict(routes=out,correct=sum(r['act']['correct'] for r in out),reliable=sum(r['act']['correct']>=57 for r in out),
                penalty=num([r['act']['penalty'] for r in out]),center_penalty=num([r['center']['penalty'] for r in out]),center_correct=sum(r['center']['correct'] for r in out),
                qualified=sum(r['qualified'] for r in out),mean_prefix=num([r['act']['prefix'] for r in out]),
                mean_delta_yaw=num([r['delta_yaw'] for r in out]),max_delta_yaw=max(r['delta_yaw'] for r in out),max_delta_pitch=max(r['delta_pitch'] for r in out))
def gate(phase,ref,alt):
    return dict(initial_support=alt['qualified']>=ref['qualified'],added_correct=alt['correct']>=ref['correct']+(2 if phase=='A' else 6),
                capped_error=alt['penalty']<=ref['penalty'],individual_reliable=phase=='A' or alt['reliable']>=ref['reliable'])
def calc(phase):
    out={}
    for arm in ['ready-affine','ready-lk']:
        files=sorted((H/'scores'/phase).glob('*-'+arm+'.json'));assert len(files)==(4 if phase=='A' else 6)
        out[arm]={m:summarize(files,m) for m in MODES+['O']}
    return out
if __name__=='__main__':
    phase=sys.argv[1]
    result=calc(phase);wr(H/f'phase-{phase}.json',result);primary=result['ready-affine']
    if phase=='A':
        ranking=sorted(MODES[1:],key=lambda m:(-primary[m]['correct'],primary[m]['penalty'],primary[m]['mean_delta_yaw'],MODES.index(m)))
        checks={m:gate('A',primary['B'],primary[m]) for m in ranking}
        choices=[m for m in ranking if all(checks[m].values())];chosen=(choices or ranking)[0]
        wr(H/'selection.json',dict(method=chosen,old_gate=bool(choices),checks=checks,order=ranking))
    else:
        selection=rd(H/'selection.json');chosen=selection['method'];g=gate('B',primary['B'],primary[chosen])
        wr(H/'deploy.json',dict(method=chosen,approved=bool(selection['old_gate'] and all(g.values())),A=selection['old_gate'],B=g,
             selector_sha256=digest(H/'selector.py'),selection_sha256=digest(H/'selection.json'),phase_b_sha256=digest(H/'phase-B.json')))
    print(phase,'chosen',chosen,{m:(r['qualified'],r['correct'],round(r['penalty'],3),r['reliable']) for m,r in primary.items()},flush=True)
