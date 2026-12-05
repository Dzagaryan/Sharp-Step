"""Averaging and paired intervals use each independent native world once."""
from selection import *
import sys
def ci(diff):
    diff=np.asarray(diff);idx=np.random.default_rng(411027).integers(0,len(diff),(24000,len(diff)))
    return [float(np.mean(diff)),*np.quantile(diff[idx].mean(1),[.025,.975]).tolist(),int(np.sum(diff>0))]
def analysis(stage):
    ids=range(21,31) if stage=='val' else range(1,46)
    rows=[[read(D/stage/f'{i:04d}'/f'{j}.json') for j in (38,98)] for i in ids]
    cfg=read(D/'selection.json');keys=list(rows[0][0]['result'])
    fns=('db','mse','epe','ret','gaussian')
    def array(k,f):return np.array([np.mean([q['result'][k][f] for q in r]) for r in rows])
    def comp(k,b):
        return {f:ci((array(k,f)-array(b,f))*(-1 if f in ('epe','mse','gaussian') else 1)) for f in fns}
    table={k:{f:float(np.mean(array(k,f))) for f in fns} for k in keys}
    geoms={}
    for m in rows[0][0]['geometry']:
        vs=[[y['geometry'][m] for y in r] for r in rows]
        geoms[m]=[None if vs[0][0][i] is None else float(np.mean([[j[i] for j in q] for q in vs])) for i in range(3)]
    def dose(k,g):return np.array([np.mean([q['geometry'][k][g] for q in r]) for r in rows])
    physics={}
    if geoms['oracle'][1] is not None:
        for alt in ('instant','visual','gyro','command','legs','gyro90','sham'):
            physics[alt]=ci(dose(alt,1)-dose('oracle',1))
    by={}
    for prefix,v in cfg['comparisons'].items():
        v=v.copy()
        pairs=[('inertial:visual',v['inertial'],v['visual']),('inertial:strong',v['inertial'],v['strong']),
               ('oracle:visual',v['oracle'],v['visual']),('oracle:strong',v['oracle'],v['strong']),
               ('oracle:inertial',v['oracle'],v['inertial']),('inertial:old',v['inertial'],v['prior_best']),
               ('inertial:base',v['inertial'],'base'),('oracle:instant',v['oracle'],prefix+'/instant'),
               ('gyro:instant',prefix+'/gyro',prefix+'/instant'),('gyro:visual90',prefix+'/gyro',prefix+'/visual90'),
               ('gyro:gyro90',prefix+'/gyro',prefix+'/gyro90'),('gyro:sham',prefix+'/gyro',prefix+'/sham'),
               ('legs:gyro',prefix+'/legs',prefix+'/gyro'),('command:gyro',prefix+'/command',prefix+'/gyro')]
        if prefix=='four':pairs.extend([('bothoracle:oracle','four/bothoracle','four/oracle'),('bothoracle:strong','four/bothoracle',v['strong']),('inertial:current',v['inertial'],cfg['comparisons']['one']['inertial'])])
        by[prefix]={k:dict(a=a,b=b,metrics=comp(a,b)) for k,a,b in pairs}
    obs=[v for r in rows for v in r];out=dict(stage=stage,n_worlds=len(rows),n_windows=len(obs),n_frames=len(obs)*12,anchors=sum(q['anchors'] for q in obs),table=table,paired=by,geometry_mean=geoms,clean_measurement_mse_reduction_oracle=physics,latest_gyro_from_close_ms_range=np.array([1000*(x['cutoff']-x['latest_inertial']) for q in obs for x in q['cutoffs']]).reshape(-1)[[0,-1]].tolist())
    ages=[1000*(x['cutoff']-x['latest_inertial']) for q in obs for x in q['cutoffs']]
    out['latest_gyro_from_close_ms_range']=[min(ages),max(ages)]
    out['unsaturated_site_fraction']=float(np.mean([q['effective'][0] for q in obs]))
    (D/(stage+'-summary.json')).write_text(json.dumps(out,indent=1)+'\n')
    print(stage,'outcomes');print(json.dumps({f:{k:{m:comp['metrics'][m][:3] for m in ('db','epe')} for k,comp in v.items() if k in ('inertial:visual','inertial:strong','oracle:visual','oracle:strong','bothoracle:strong','inertial:old')} for f,v in by.items()},indent=1))
if __name__=='__main__':analysis(sys.argv[1])
