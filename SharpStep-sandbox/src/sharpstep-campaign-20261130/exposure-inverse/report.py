from pathlib import Path
import json
import numpy as np


HERE=Path(__file__).resolve().parent


def interval(v,weight):
    return dict(mean=float(v.mean()),ci=np.quantile(weight@v,[.025,.975]).tolist(),positive=int(np.sum(v>0)))


def main():
    conf=json.loads((HERE/'selection.json').read_text())
    scores={}
    for i in range(1,46):
        k=f'{i:04}'
        windows=[json.loads((HERE/'test'/k/f'{s}.json').read_text()) for s in (38,98)]
        for l in windows[0]:
            for tag in windows[0][l]:
                for field in windows[0][l][tag]:
                    scores.setdefault((l,tag,field),[]).append(np.mean([w[l][tag][field] for w in windows]))
    weights=np.random.default_rng(625519).multinomial(45,np.full(45,1/45),16000)/45
    levels={}
    for l in ('50','200','1000'):
        measured=conf['choice'][l]['measured'];v=conf['choice'][l]['visual']
        methods=sorted({m for lev,m,_ in scores if l==lev})
        section={}
        for tag in methods:
            result={}
            for peer in dict.fromkeys(('identity','visual',v,measured,'visual_wrong')):
                if peer==tag:continue
                result[peer]={}
                for metric in ('db','mse','epe','ret','gaussian'):
                    gain=(np.array(scores[l,tag,metric])-scores[l,peer,metric])*(1 if metric in ('db','ret') else -1)
                    result[peer][metric]=interval(gain,weights)
            s={}
            for field in ('db','epe','ret','gaussian'):
                t=np.stack([(np.array(scores[l,tag,field])-scores[l,peer,field])*(1 if field in ('db','ret') else -1) for peer in ('identity','isotropic','visual')],axis=1)
                s[field]=dict(mean=float(t.mean(0).min()),ci=np.quantile((weights@t).min(1),[.025,.975]).tolist())
            result['strongest_visual']=s
            section[tag]=dict(means={m:float(np.mean(scores[l,tag,m])) for m in ('db','epe','ret','mse')},gains=result)
        levels[l]=dict(selected=conf['choice'][l],methods=section)
    (HERE/'results.json').write_text(json.dumps(dict(worlds=45,windows=90,levels=levels),allow_nan=False,indent=1)+'\n')

if __name__=='__main__':
    main()
