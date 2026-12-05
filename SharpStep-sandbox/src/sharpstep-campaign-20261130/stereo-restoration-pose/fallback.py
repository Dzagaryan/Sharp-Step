"""Uncapped errors with the identical causal inertial fallback on rejected PnP."""
import numpy as np
from scipy.spatial.transform import Rotation
from common import HERE,SOURCE,FLU_FROM_OPTICAL,read,write,specs,reference
from fusion import measured_rotation

def run(phase):
    settings=read(HERE/'selection.json');results=read(HERE/(phase+'-results.json'))
    output={}
    for light in (50,200,1000):
        q=results[str(light)]
        m=f'{12 if light==1000 else 20}-motion'
        controls=sorted(name for name in q['own']['absolute'] if '-' in name and name.split('-')[1] not in ('rgb','motion','video','task'))
        rows={a:{name:[] for name in controls+[m,'inertial']} for a in ('own','fixed')}
        for s in specs(phase):
            rid=s['clip_id']; directory=HERE/'records'/phase/rid
            windows=read(directory/'complete.json')['windows']
            assert len(windows)==2
            with np.load(SOURCE[phase]/'motion'/f'{rid}.npz') as z:
                ts,arr,g=reference.sensors(z)
            route={a:{key:[] for key in methods} for a,methods in rows.items()}
            for start in windows:
                report=read(directory/f'{start}-{light}.json')
                with np.load(HERE/'captures'/phase/rid/f'{start}.npz') as z:cs=z['centers']
                t0,t1=cs[[0,-1]];use=arr<=t1+1e-10
                step=measured_rotation(ts[use],g[use],t0,t1,t1)
                predicted=Rotation.from_matrix(FLU_FROM_OPTICAL.T@step@FLU_FROM_OPTICAL)
                true=Rotation.from_rotvec(report['reference']['rotation_vector'])
                fallback=[np.rad2deg((true.inv()*predicted).magnitude()),1000*np.linalg.norm(report['reference']['translation_m'])]
                for a,methods in route.items():
                    for key,x in methods.items():
                        obj=report['methods'][key][a] if key!='inertial' else None
                        if not obj or not obj['ok']:vals=[fallback,*[(v,w) for v,w in [(5.,100.),(15.,250.),(30.,500.)]]]
                        else:
                            e=[obj['orientation_deg'],obj['translation_mm']]
                            vals=[e,*[np.minimum(e,[v,w]) for v,w in [(5.,100.),(15.,250.),(30.,500.)]]]
                        x.append(vals)
            for a,methods in rows.items():
                for key in methods:methods[key].append(np.mean(route[a][key],axis=0))
        out={}
        for a,methods in rows.items():
            arr={key:np.array(x) for key,x in methods.items()};n=len(arr[m]);w=np.random.default_rng(916503).multinomial(n,[1/n]*n,20000)/n
            table={}
            for j,variant in enumerate(('imu_fallback_uncapped','cap5_100','cap15_250','cap30_500')):
                if j==2:
                    expected=q[a]['comparisons']['strongest_classical']
                table[variant]={}
                for dim,metric in enumerate(('rotation_deg','translation_mm')):
                    delta=np.stack([arr[c][:,j,dim]-arr[m][:,j,dim] for c in controls],axis=1)
                    av=delta.mean(0);k=av.argmin()
                    value=float(av[k])
                    if j==2:assert abs(value-expected[metric]['gain'])<1e-8
                    table[variant][metric]=dict(candidate=float(arr[m][:,j,dim].mean()),control=controls[k],gain=value,ci=np.quantile((w@delta).min(1),[.025,.975]).tolist())
            table['inertial_only']=arr['inertial'][:,0].mean(0).tolist()
            out[a]=table
        output[light]=out
    write(HERE/(phase+'-fallback.json'),output)
if __name__=='__main__':
    import sys
    run(sys.argv[1])
