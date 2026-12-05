"""Analyze the exploratory runs under the actual measured cost of the deployed localizer."""
import csv,json
import numpy as np
from design import D,dump
from evaluate import route,load,csvout

def main():
    folder=D/'dev';spec=load(folder/'live-design.json');arms=spec['arms']
    rows=[];by={};available=[]
    for c in spec['clips']:
        for m in arms:
            path=folder/'runs'/c['clip_id']/m
            stat,_=route(path,c,m);rows.append(stat);by[c['clip_id'],m]=stat
            log=load(path/'vision/audit.json')
            for h in log['images']:
                recomputed=h['center']+.01265+h['cost_ms']*.001
                assert abs(recomputed-h['ready'])<1e-10
            for w in log['writes']:
                matched=[h for h in log['images'] if h['ready']<=w['t']+1e-10 and h['center']>=w['t']-.32 and h['ok']]
                assert w['frame']==(matched[-1]['id'] if matched else -1)
            ages=[]
            for h in log['images']:
                vs=[w for w in log['writes'] if w['frame']==h['id']]
                ages.append((vs[0]['t']-h['center'])*1e3 if vs else 1.e9)
            available.append({'case':c['clip_id'],'arm':m,'first_ages_ms':ages})
    means={m:{k:np.mean([r[k] for r in rows if r['arm']==m]) for k in ('err','p95','visible','band','fresh','cost95_ms','local_conditioned','travel','detect','age_used_ms')} for m in arms}
    rng=np.random.default_rng(864912);ix=rng.integers(len(spec['clips']),size=(12000,len(spec['clips'])))
    fx={}
    for m in arms[:2]:
        d=np.array([by[c['clip_id'],m]['err']-by[c['clip_id'],'tiny-live']['err'] for c in spec['clips']])
        lo,hi=np.quantile(d[ix].mean(1),[.025,.975])
        fx[m]=dict(reduction=d.mean(),lo=lo,hi=hi,wins=int(np.sum(d>0)),by_case=d.tolist())
    result=dict(runs=len(rows),applied=sum(r['writes'] for r in rows),images=sum(r['captures'] for r in rows),means=means,effects=fx,available=available)
    dump(folder/'live-results.json',result);csvout(folder/'live-scores.csv',rows)
    fmt=lambda x,n=3:f'{x:.{n}f}'.replace('.',',')
    report=['## Дополнение по фактической длительности доступного обработчика',
          f"""Калибровочная среда и собственная среда нативного симулятора дали разное время обработки одного и того же входа. На прежних шести DEV поэтому выполнены ещё {len(rows)} замкнутых исполнений, с {result['images']} экспозициями и {result['applied']} приложенными 12D-командами. Время присвоено отдельно каждому завершившемуся кадру по реально измеренной в этом же процессе длительности от RAW12 до координаты. Время транспорта исходных байтов 0,65 мс и время считывания 2 мс по-прежнему моделируются, расчёт кадра из физической сцены исключён из стоимости сенсора. Для всех действий независимый аудит проверил именно последний действительно доступный ID. Это описательная проверка на повторно открытых мирах. [Дизайн перед запуском](LIVE-CLOCK.md) · [Результаты каждого действия и мира](dev/live-results.json)"""]
    table=['| Оператор | Снижение ошибки к MHC, px192 | Ошибка наведения | p95 наведения | Свежее действие, % | ISP + поиск p95, мс |',
           '|---|---:|---:|---:|---:|---:|']
    for m,txt in zip(arms,['MHC','Wiener → MHC','Обученный ISP']):
        v=means[m]
        table.append(f"| {txt} | {fmt(means['mhc-live']['err']-v['err'])} | {fmt(v['err'])} | {fmt(v['p95'])} | {fmt(v['fresh']*100,1)} | {fmt(v['cost95_ms'],2)} |")
    report.append('\n'.join(table))
    def effect(m):
        q=fx[m]
        return f"{fmt(q['reduction'])} [{fmt(q['lo'])}; {fmt(q['hi'])}], положительное значение в {q['wins']}/6"
    report.append(f"При действительной стоимости уменьшение механической ошибки обученным ISP к MHC {effect('mhc-live')}, к Wiener {effect('wiener-live')} px192. Порог допуска практического эффекта составлял 0,20 px192. Отдельная калибровка времени может сильно менять долю полученных свежих ID и её нужно проводить на исполнительном хосте. Исходные зарегистрированные 54 испытания сохранены отдельно.")
    p=D/'README.md';cut=p.read_text().split('\n## Дополнение по фактической длительности')[0].rstrip()
    p.write_text(cut+'\n\n'+'\n\n'.join(report)+'\n')
if __name__=='__main__':main()
