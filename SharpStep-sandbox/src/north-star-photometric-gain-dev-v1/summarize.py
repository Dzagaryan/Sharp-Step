import argparse,json
from pathlib import Path
import numpy as np
from scipy.stats import t
HERE=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
def iv(v):
    n=len(v)
    if not n:return dict(n=0,mean=None,ci=None)
    m=float(np.mean(v));e=float(t.ppf(.975,n-1)*np.std(v,ddof=1)/np.sqrt(n)) if n>1 else None
    return dict(n=n,mean=m,ci=[m-e,m+e] if e is not None else None)
M=['epe','retention','scene_full','scene_crop','gain_full','gain_crop']
def loc(d,cut):
    j=d['mixed'];i=np.arange(102);s=np.arange(0,96,12)
    if cut=='sliding':s=np.arange(91)
    elif cut=='first7':s=s[(s<=j)&(j<s+12)];i=i[j:j+7]
    elif cut in ('dark','bright'):
        after=(d['after']==50)==(cut=='dark');s=s[s>j] if after else s[s+11<j];i=i[j+1:] if after else i[:j]
    return s,i
def values(d,cut):
    s,ids=loc(d,cut);w=[d['windows'][int(k)] for k in s];good=[v for v in w if v['support']]
    v={}
    for k,photo in d['photo'].items():
        a=np.asarray(photo,dtype='f8')[ids]
        v[k]=(np.mean([r['scores'][k] for r in good],axis=0).tolist() if good else [None,None])+[None if np.isnan(a[:,i]).any() else float(a[:,i].mean()) for i in range(4)]
    return dict(assigned=len(w),good=len(good),tracks=sum(x['support'] for x in good),frames=len(ids),v=v)
def quality(arr,cut):
    rows={('-'.join(d['row'])):values(d,cut) for d in arr};states={}
    modes=list(next(iter(rows.values()))['v']);co={}
    for id in sorted({d['row'][0] for d in arr}):
        sub=[r['v'] for k,r in rows.items() if k.startswith(id+'-')];assert len(sub)==2
        states[id]={k:[float(np.mean([r[k][j] for r in sub])) if all(r[k][j] is not None for r in sub) else None for j in range(6)] for k in modes}
    pairs=[]
    for device in ['ideal','fixed','auto']:
        for post in ['raw','Photon']+([] if device=='ideal' else ['known']):
            pairs.append((f'{device}-L/{post}',f'{device}-F8/{post}'))
    for device in ['fixed','auto']:
        for ctrl in ['F8','L']:
            for post in ['raw','Photon']:pairs.append((f'{device}-{ctrl}/{post}',f'ideal-{ctrl}/{post}'))
            pairs.append((f'{device}-{ctrl}/known',f'{device}-{ctrl}/Photon'))
    for ctrl in ['F8','L']:
        for post in ['raw','Photon','known']:pairs.append((f'auto-{ctrl}/{post}',f'fixed-{ctrl}/{post}'))
    for a,b in pairs:
        co[a+' vs '+b]={m:iv([(r[a][j]-r[b][j])*(-1 if j==0 else 1) for r in states.values() if r[a][j] is not None and r[b][j] is not None]) for j,m in enumerate(M)}
    return dict(coverage={k:sum(v[k] for v in rows.values()) for k in ['assigned','good','tracks','frames']},absolute={k:{m:iv([r[k][j] for r in states.values() if r[k][j] is not None]) for j,m in enumerate(M)} for k in modes},states=states,contrasts=co)
def run(root):
    arr=[read(p) for p in sorted((root/'scores').glob('*.json'))];assert len(arr)==8
    values={};sat={};event={};diag={};methods=list(arr[0]['photo']);devices=list(arr[0]['frames'])
    for subname,sub in [('all',arr),('up',[r for r in arr if r['after']==5000]),('down',[r for r in arr if r['after']==50])]:
        for cut in ['all','sliding','dark','bright','first7']:
            key=subname+'/'+cut;values[key]=quality(sub,cut);sat[key]={}
            for device in devices:
                per={}
                for s in sorted({v['row'][0] for v in sub}):
                    cases=[v for v in sub if v['row'][0]==s];means=[]
                    for d in cases:
                        _,ids=loc(d,cut);rows=[d['frames'][device][i] for i in ids]
                        means.append([float(np.mean([r[k] for r in rows])) for k in ['output_zero','output_255','low','high','q90','ms','estimate']])
                    per[s]=np.mean(means,0).tolist()
                sat[key][device]={k:iv([r[j] for r in per.values()]) for j,k in enumerate(['zero','white','low','high','q90','ms','estimated_e8'])}
    counts={m:dict(found_stop=0,false_go_frames=0,false_before_signal=0,changed_first_vs_ideal_same=0) for m in methods}
    for d in arr:
        path='-'.join(d['row']);c=np.array(d['centers']);sw=d['switch'];mix=d['mixed'];first=int(np.searchsorted(c,sw));kind=d['row'][-1];target=d['target_q90'];diag[path]={}
        st=read(HERE.parent/'north-star-light-switch-temporal-post-v1/scores'/(path+'.json'));ref=st['first_physical_red']
        for m,records in d['frames'].items():
            q=np.array([u['q90'] for u in records]);ok=(q>=.75*target)&(q<=1.25*target);new=next((j for j in range(first,100) if ok[j:j+3].all()),None)
            diag[path][m]=dict(recovery_frame=new,recovery_ms=float((c[new]-sw)*1000) if new is not None else None,first_center_after=first,mixed=mix,
                              first7_q90=q[mix:mix+7].tolist(),first7_white=[z['white'] for z in records[mix:mix+7]],first7_saturated=[z['output_255'] for z in records[mix:mix+7]],first7_low=[z['low'] for z in records[mix:mix+7]],first7_ms=[z['ms'] for z in records[mix:mix+7]],short_count=sum(z['ms']==8 for z in records),different_shutter_vs_ideal=sum(v['ms']!=u['ms'] for v,u in zip(records,d['frames']['ideal-'+m.split('-')[1]],strict=True)),physical_fullwell=sum(v['physical_fullwell_channels'] for v in records))
        event[path]={}
        for m,stream in d['events'].items():
            ids=[i for i,z in enumerate(stream) if z['decision']=='stop'];first_st=next(iter(ids),None)
            false=sum(ref is None or i<ref for i in ids)
            event[path][m]=dict(first_stop=first_st,first_red=ref,false= false,red_fraction=stream[ref]['estimated_red_fraction'] if ref is not None else None)
            counts[m]['found_stop']+=int(kind=='stop' and first_st is not None)
            if kind=='go':counts[m]['false_go_frames']+=false
            else:counts[m]['false_before_signal']+=false
            comp=m.split('-')[1].split('/')[0];post=m.split('/')[1];baseline='ideal-'+comp+'/'+('Photon' if post=='known' else post)
            old=next((i for i,z in enumerate(d['events'][baseline]) if z['decision']=='stop'),None)
            counts[m]['changed_first_vs_ideal_same']+=int(kind=='stop' and first_st!=old)
    gates={}
    for device in ['ideal','fixed','auto']:
        k=device+'-L/Photon vs '+device+'-F8/Photon';v=values['all/all']['contrasts'][k];flags=[v[m]['ci'][0]>=n for m,n in zip(M[:4],[.020,-.03,-.1,-.1])];gates[device]=dict(zip(M[:4],flags));gates[device]['joint']=all(flags)
    finite=sum(x is None for d in arr for p in d['photo'].values() for z in p for x in z)
    (root/'results.json').write_text(json.dumps(dict(quality=values,saturation=sat,recovery=diag,events=event,event_summary=counts,gates=gates,nonfinite_frame_PSNR_components=finite),separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE);v=p.parse_args();run(v.out)
