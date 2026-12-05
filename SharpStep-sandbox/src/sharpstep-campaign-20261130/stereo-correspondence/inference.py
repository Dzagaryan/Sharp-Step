import sys
from pathlib import Path
import numpy as np
from rigstudy import HERE,IMAGES,read,write,design
from vo import methods

def observations(stage,names):
    result={key:[] for key in names};cost={key:[] for key in names};q=[]
    caps=np.array([15.,250.])
    for item in design(stage):
        key=item['clip_id'];folder=HERE/'scores'/stage/key
        wins=read(folder/'complete.json')['windows']
        files={s:read(folder/f'{s}.json') for s in wins};q.extend(files.values())
        for name in names:
            rows=[]
            for s in (38,98):
                if s not in files:rows.append([15.,250.,0.,15.,250.,0.]);continue
                f=files[s];o=f['est'][name];v=np.array(o['errors'] if o['ok'] else caps)
                backup=o['errors'] if o['ok'] else f['backup']
                rows.append([*np.minimum(v,caps),float(o['ok']),*backup,float(o['total_ms'])]);cost[name].append(o['total_ms'])
            result[name].append(np.mean(rows,axis=0))
    return {key:np.array(v) for key,v in result.items()},cost,q

def freeze():
    names=methods();arr,cost,_=observations('dev',names)
    runnable=[n for n in names if not n.startswith('sharp/') and '_matched' not in n]
    score={k:float(.5*(arr[k][:,0]/15+arr[k][:,1]/250).mean()) for k in runnable}
    best=min(score.values())
    def choose(keys):
        low=min(score[k] for k in keys);near=[k for k in keys if score[k]<low+.002+1e-12]
        return min(near,key=lambda k:(np.median(cost[k]),k))
    candidate=choose(runnable)
    selected={candidate}
    image,det,tr,path=candidate.split('/')
    controls=('20-bm3d_four','12-recursive','20-single','20-video','20-motion')
    for im in controls:
        for de,t,pol in [('orb','lk','direct'),('orb','lk','chain'),('orb','lk','merge'),('orb','lk','rescue'),(det,tr,path),(det,'lk','direct')]:
            key='/'.join((im,de,t,pol))
            if key in names:selected.add(key)
    # Measured full matched-support diagnostic on the two prespecified images independent of winner.
    for im in ('20-motion','20-bm3d_four'):
        for trk in ('support','support_matched','lk_matched'):
            selected.add('/'.join((im,'orb',trk,'direct')))
    for im in ('20-bm3d_four','20-motion',image,'sharp'):
        for pol in ('direct','chain','rescue','merge'):selected.add('/'.join((im,'grid','lk',pol)))
    selected.add('sharp/orb/lk/direct')
    classical_new=choose([k for k in runnable if k.split('/')[0] in ('20-bm3d_four','12-recursive','20-single')])
    selected.add(classical_new)
    output=dict(candidate=candidate,best_classical_new=classical_new,methods=sorted(selected),
        dev_selection={k:dict(score=score[k],median_frontend_ms=float(np.median(cost[k]))) for k in sorted(score,key=score.get)})
    target=HERE/'frozen.json'
    if target.exists():assert read(target)==output
    else:write(target,output)

def summarize(stage):
    manifest=read(HERE/'frozen.json');names=methods() if stage=='dev' else manifest['methods']
    arr,cost,rows=observations(stage,names);n=len(design(stage));weights=np.random.default_rng(714116).multinomial(n,[1/n]*n,20000)/n
    pick=manifest['candidate'];im,det,tr,policy=pick.split('/')
    classic=('12-recursive','20-single','20-bm3d_four')
    groups={
        'one_right_ORB_LK':[a+'/orb/lk/direct' for a in classic],
        'two_right_ORB_LK':[k for k in names if k.split('/')[0] in classic and '/orb/lk/' in k],
        'same_geometry_classic':[f'{a}/{det}/{tr}/{policy}' for a in classic if f'{a}/{det}/{tr}/{policy}' in names],
        'strongest_development_classic':[manifest['best_classical_new']],
        'own_image_LK_ORB':[im+'/orb/lk/direct'],
        'matched_motion_vs_video':[f'20-video/{det}/{tr}/{policy}'],
        'matched_motion_vs_classic':[f'20-bm3d_four/{det}/{tr}/{policy}'],
        'support_motion':['20-motion/orb/lk/direct'],
        'support_classic':['20-bm3d_four/orb/lk/direct'],
        'support_motion_matched':['20-motion/orb/lk_matched/direct'],
        'support_classic_matched':['20-bm3d_four/orb/lk_matched/direct']}
    cand_by={k:pick for k in groups}
    for name,label in [('motion','20-motion'),('classic','20-bm3d_four')]:
        cand_by['support_'+name]=label+'/orb/support/direct';cand_by['support_'+name+'_matched']=label+'/orb/support_matched/direct'
    for tag in ('matched_motion_vs_video','matched_motion_vs_classic'):cand_by[tag]=f'20-motion/{det}/{tr}/{policy}'
    results={}
    for name,allowed in groups.items():
        allowed=[a for a in allowed if a in arr]
        chosen=cand_by[name]
        if not allowed or chosen not in arr:continue
        fields={}
        for i,unit in enumerate(('rotation_deg','translation_mm','success','fallback_rotation_deg','fallback_translation_mm')):
            delta=np.stack([(-1 if i==2 else 1)*(arr[k][:,i]-arr[chosen][:,i]) for k in allowed],axis=1);v=delta.mean(0);idx=int(v.argmin())
            fields[unit]=dict(control=allowed[idx],gain=float(v[idx]),ci=np.quantile((weights@delta).min(1),[.025,.975]).tolist(),positive_worlds=int((delta[:,idx]>0).sum()))
        results[name]=dict(candidate=chosen,metrics=fields,useful_joint=bool(fields['rotation_deg']['gain']>=.10 and fields['rotation_deg']['ci'][0]>0 and fields['translation_mm']['gain']>=5. and fields['translation_mm']['ci'][0]>0 and fields['success']['ci'][0]>=-.05))
    absolute={}
    for k in names:
        vals=[row['est'][k] for row in rows];ok=[v for v in vals if v['ok']]
        u=[x for v in vals for x in v['updates']]
        absolute[k]=dict(assigned=arr[k].mean(0).tolist(),valid=len(ok),uncapped_valid=np.mean([v['errors'] for v in ok],axis=0).tolist() if ok else None,
          median_valid=np.median([v['errors'] for v in ok],axis=0).tolist() if ok else None,
          frontend_ms_p50_p95=np.quantile(cost[k],[.5,.95]).tolist(),per_update_p50_p95=np.quantile(u,[.5,.95]).tolist() if u else None)
    write(HERE/(stage+'-results.json'),dict(worlds=n,observed=len(rows),candidate=pick,absolute=absolute,comparisons=results))
if __name__=='__main__':
    if sys.argv[1]=='freeze':freeze()
    else:summarize(sys.argv[1])
