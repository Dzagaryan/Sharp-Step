from analyze_geometry import *
from summary import summarize
ARMS=['g','s','base','z','t','zt','zt_dis','select','select_near']
from endpoint_audit import endpoint
phase=sys.argv[1]
primary=('base','z','t','zt','zt_dis','select','select_near')
if phase=='train':names=[r['clip_id'] for r in specs()[:15]];modes=ARMS
else:names=[r['clip_id'] for r in specs()[30:45]];modes=read(P/'choice.json')['evaluation_arms']
comps=[(m,'g') for m in modes if m!='g']+[(m,'s') for m in modes if m not in ('g','s')]+[(a,b) for a,b in [('zt','z'),('zt','t'),('z','base'),('t','base'),('zt_dis','zt'),('select','zt')] if a in modes and b in modes]
x=summarize(phase,names,comps)
if phase=='train':
    metrics={}
    for m in primary:
        d=x['contrasts'][m+'-g'];q=endpoint(phase,names,(m,'g'));pooled=q['id_pooled'][0]
        metrics[m]=dict(full=d['all_db'][0],local=d['near1_db'][0],epe=d['near_epe'][0],ret=d['near_ret'][0],id_epe=pooled[0],id_ret=pooled[1])
    eligible=[m for m,d in metrics.items() if d['full']>=.20 or (d['epe']>=.020 and d['ret']>0 and d['local']>0)]
    # For equal eligibility prefer wider optical effect. If none pass, retain one diagnosed optical comparison on the old corpus.
    chosen=max(eligible,key=lambda m:metrics[m]['full']) if eligible else max(metrics,key=lambda m:metrics[m]['local'])
    write(P/'choice.json',dict(mode=chosen,eligible=eligible,metrics=metrics,evaluation_arms=sorted({'g','s','base','z','t','zt',chosen})))
print(phase,x['geom'])
for k,d in x['contrasts'].items():
 if k.endswith('-g'):
    print(k,{m:np.round(d[m][:3],3) for m in ('all_db','near1_db','near_epe','near_ret')})
