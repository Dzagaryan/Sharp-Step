from physical_io import *
from aggregate import interval
def main():
    vals=[read(p) for p in sorted((P/'mechanism').glob('*.json'))];assert len(vals)==24
    out=dict(kin={k:np.mean([r['metrics'][k] for r in vals]) for k in vals[0]['metrics']},contrasts={})
    for m,b in [('working','g'),('lidar_translation','g'),('lidar_se3','g'),('lidar_translation','working'),('lidar_se3','working')]:
        out['contrasts'][m+'-'+b]={}
        for reg in ('all','near1','one_three','far'):
            x=[]
            for j in range(0,24,4):
                zz=[r['methods'][m][reg]['db']-r['methods'][b][reg]['db'] for r in vals[j:j+4] if r['methods'][m][reg]['db'] is not None]
                x.append(np.mean(zz) if zz else None)
            out['contrasts'][m+'-'+b][reg]=interval(x)
    point=read(P/'lidar-ids.json');out['lidar_ids']={}
    for crop in ('central','lower'):
        rr=[r for r in point if r['crop']==crop];total={}
        for reg in rr[0]['depth']:
            count=sum(r['depth'][reg]['n'] for r in rr);stereo=sum(r['depth'][reg]['stereo_near'] for r in rr);delta={}
            for m in ['select','zt_dis','s']:
                c={k:sum(r['depth'][reg]['differences_to_gyro'][m][k] for r in rr) for k in ['ret','epe']}
                delta[m]=dict(epe=c['epe']/count if count else None,ret=100*c['ret']/count if count else None)
            total[reg]=dict(n=count,stereo_near=stereo,contrasts=delta)
        out['lidar_ids'][crop]=total
    sens=read(P/'lidar-range-results.json');out['lidar_min_range_sensitivity']={}
    for crop in ('central','lower'):
        rr=[r for r in sens if r['crop']==crop]
        out['lidar_min_range_sensitivity'][crop]={m:sum(r['metrics'][m]['all']['inv_abs'] for r in rr)/sum(r['metrics'][m]['all']['matched'] for r in rr) for m in ('ref','base','adv')}
    alt=[read(q) for q in sorted((P/'mechanism-low').glob('*.json'))]
    if len(alt)==24:
        out['low_frequency_contrasts']={k:interval([np.mean([v['methods'][k]['all']['db']-v['methods']['g']['all']['db'] for v in alt[j:j+4]]) for j in range(0,24,4)]) for k in ('working','lidar_translation','lidar_se3')}
    write(P/'mechanisms.json',out)
if __name__=='__main__':main()
