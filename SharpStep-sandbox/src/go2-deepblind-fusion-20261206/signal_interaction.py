"""Does raw telemetry change the RGB improvement from a direct controller input?"""
import csv
from collections import defaultdict
import numpy as np
from confirmed_pairs import sources,rows
from data import read
from selection import digest
from study_data import HERE,save_json,write_rows

ROOT=HERE/'signal-interaction'
ARMS=('path','path_commands','path_sensors','full')


def register():
    path=ROOT/'registration.json'
    fixed={name:digest(p) for name,p in [('analysis',HERE/'signal_interaction.py'),('design',ROOT/'protocol.txt')]}
    if path.exists():
        if read(path)['files']!=fixed:raise ValueError('Signal interaction design changed')
        return
    if (HERE/'round3/freeze.json').exists():raise ValueError('Third-series registration too late')
    save_json(path,dict(files=fixed,series_1='retrospective',series_2='retrospective',
                        series_3='secondary; before confirmatory scores and model freeze'))


def estimate(stage,arch,lock,root,roster):
    dest=ROOT/('series-'+str(stage))/arch
    paths=[[root/f'{arch}-{arm}-{s}'/'native.csv' for arm in ARMS] for s in lock['seeds']]
    if any(not p.is_file() for run in paths for p in run):return
    signature={'cohort':digest(roster),'model_lock':digest(sources(stage)[0]),
               **{str(p.relative_to(root)):digest(p) for run in paths for p in run}}
    if (dest/'sources.json').exists() and read(dest/'sources.json')==signature:return
    tags={}
    for r in rows(roster):
        key=r['family'],r['route'],r['frame']
        if key in tags:raise ValueError('Duplicate group row')
        tags[key]=(r['strong']=='1',r['strong']=='1' and r['cmd_near_contact']=='1')
    names=('strong','strong_cmd_near_contact')
    means={};counts={}
    for gi,g in enumerate(names):
        keys=[k for k in tags if tags[k][gi]]
        fam=sorted({k[0] for k in keys})
        means[g]=np.zeros((len(fam),len(paths),len(ARMS)))
        counts[g]=(len(keys),len({k[1] for k in keys}),fam)
    for si,run in enumerate(paths):
        for ai,path in enumerate(run):
            groups=[defaultdict(list) for _ in names];seen=set()
            with path.open() as stream:
                for r in csv.DictReader(stream):
                    key=r['family'],r['route'],r['frame']
                    if key in seen:raise ValueError(('Duplicated score',path,key))
                    seen.add(key)
                    for gi,flag in enumerate(tags[key]):
                        if flag:groups[gi][key[0]].append(float(r['mse']))
            if seen!=tags.keys():raise ValueError(('Incomplete score',path))
            for gi,g in enumerate(names):
                means[g][:,si,ai]=[np.mean(groups[gi][f]) for f in counts[g][2]]
    result=[];records=[]
    for g,v in means.items():
        n,routes,families=counts[g]
        if not n:continue
        def effects(x):
            p,pc,ps,pcs=np.moveaxis(x,-1,0)
            without=100*(p-pc)/p;with_sensors=100*(ps-pcs)/p
            return np.stack((without,with_sensors,with_sensors-without),axis=-1)
        for i,f in enumerate(families):
            for j,s in enumerate(lock['seeds']):
                records.append(dict(group=g,seed=s,family=f,**{a:v[i,j,k] for k,a in enumerate(ARMS)}))
        point=effects(v.mean((0,1)));nf=len(families)
        summary=dict(group=g,frames=n,routes=routes,families=nf,starts=len(paths),
                     commands_without_raw_pp=point[0],commands_with_raw_pp=point[1],interaction_pp=point[2],
                     low='',high='',crossed_low='',crossed_high='')
        if nf>=2:
            rng=np.random.default_rng(126206);draw=rng.integers(nf,size=(20000,nf))
            seeds=rng.integers(len(paths),size=(len(draw),len(paths)))
            summary['low'],summary['high']=np.quantile(effects(v.mean(1)[draw].mean(1))[:,-1],(.025,.975))
            cross=v[draw[:,:,None],seeds[:,None,:]].mean((1,2))
            summary['crossed_low'],summary['crossed_high']=np.quantile(effects(cross)[:,-1],(.025,.975))
        result.append(summary)
    write_rows(dest/'family-seed.csv',records);write_rows(dest/'groups.csv',result);save_json(dest/'sources.json',signature)


def build():
    register()
    for stage in (1,2,3):
        freeze,root,roster=sources(stage)
        if not freeze.is_file() or not roster.is_file():continue
        lock=read(freeze)
        for arch in dict.fromkeys((lock['selected']['full'],lock['selected']['balanced'])):
            estimate(stage,arch,lock,root,roster)


def paragraph(stage,arch,num):
    file=ROOT/('series-'+str(stage))/arch/'groups.csv'
    if not file.is_file():return ''
    a=next(r for r in rows(file) if r['group']=='strong')
    verdict='Интервал включает ноль.' if float(a['low'])<=0<=float(a['high']) else (
            'При подключении сырых датчиков выигрыш от команд оказался меньше.' if float(a['high'])<0 else
            'При подключении сырых датчиков выигрыш от команд оказался больше.')
    return ('<p>Как сырые датчики изменили пользу прямой команды? На тех же сильных кадрах разность эффектов равна '+
            num(float(a['interaction_pp']),3)+' п. п. ['+num(float(a['low']),3)+'; '+num(float(a['high']),3)+
            '] от MSE варианта «картинка + траектория камеры». '+verdict+'</p>')


if __name__=='__main__':build()
