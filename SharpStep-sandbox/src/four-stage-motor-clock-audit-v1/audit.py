"""Independent reconstruction of motor use from primary live-replay journals."""
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
EXP=HERE.parent/'four-stage-rates-live-v1'
IDS=tuple(range(6,66))
TYPES=['A','B-fast','V-fast','B-slowimu','V-slowimu','B-slowenc','V-slowenc','B-slowfoot','V-slowfoot']
METRICS=('center_to_raw','raw_to_ready','ready_to_poll','poll_to_applied','ready_to_applied','center_to_ready','center_to_applied',
         'optical_center_to_last_row','last_row_to_raw','callback_center_to_applied','motor_age_native','ready_to_first_poll','first_poll_to_chosen_poll','poll_period')
MS=1e3


def percent(x):
    a=np.asarray(x)
    return dict(n=len(a),median=float(np.median(a)) if len(a) else None,
                p95=float(np.quantile(a,.95,method='inverted_cdf')) if len(a) else None)


def read_case(rid,arm,expected):
    folder=EXP/'cases'/f'rates{rid:02d}-{arm}'
    events=json.loads((folder/'events.json').read_text())
    with np.load(folder/'wall-clock.npz') as z:
        epoch=float(z['epoch'])
        clock=z['time_s'];host=z['host_s']
    acts=events['acts']
    polls=np.array([a['poll_host'] for a in acts])
    assert np.all(np.diff(polls)>0)
    used={}
    for a in acts:
        if a['selected'] is not None:
            frame=a['selected']
            assert frame not in used
            used[frame]=a
    result={}
    for f in events['frames']:
        i=f['frame']
        if i not in IDS:
            continue
        c=f['center_s'];base=epoch+c
        raw=f['raw_host'];ready=f['ready_host']
        row=dict(frame=i,center_native_s=c,allowable_host_ms=(base-epoch)*MS,
                 optical_center_to_last_row=(f['last_row_end_s']-c)*MS,
                 last_row_to_raw=(raw-(epoch+f['last_row_end_s']))*MS,center_to_raw=(raw-base)*MS,
                 raw_to_ready=(ready-raw)*MS,center_to_ready=(ready-base)*MS)
        assert raw<=ready and base<=raw
        if i in used:
            a=used[i]
            poll=a['poll_host'];applied=a['applied_host'];tick=a['tick']
            assert ready<=poll<=applied
            first=np.searchsorted(polls,ready)
            assert first<=tick and acts[first]['tick']==first and acts[tick]['tick']==tick
            row.update(native_tick=tick,native_s=a['sim'],poll_to_applied=(applied-poll)*MS,
                       ready_to_poll=(poll-ready)*MS,ready_to_applied=(applied-ready)*MS,
                       first_poll_to_chosen_poll=(poll-polls[first])*MS,missed_polls=int(tick-first),
                       ready_to_first_poll=(polls[first]-ready)*MS,center_to_applied=(applied-base)*MS,
                       callback_center_to_applied=(applied-np.interp(c,clock,host))*MS,
                       motor_age_native=(a['sim']-c)*MS,poll_period=(poll-polls[tick-1])*MS)
            assert abs(row['center_to_applied']-row['center_to_raw']-row['raw_to_ready']-row['ready_to_applied'])<1e-7
        result[i]=row
    assert tuple(sorted(result))==IDS
    stats=aggregate(list(result.values()))
    ex=expected[f'rates{rid:02d}-{arm}']['timing']
    assert stats['selected']==ex['selected']
    for our,their in [('center_to_raw','raw_p95'),('raw_to_ready','raw_to_rgb_p95'),('center_to_ready','ready_p95'),('center_to_applied','delivered_only_motor_p95')]:
        assert abs(stats[our]['p95']-ex[their])<1.e-5,(rid,arm,our,stats[our],ex[their])
    return result,stats


def aggregate(rows):
    out={key:percent([r[key] for r in rows if key in r]) for key in METRICS}
    selected=[r for r in rows if 'native_tick' in r]
    out.update(assigned=len(rows),selected=len(selected),missed_first_poll=sum(r['missed_polls']>0 for r in selected))
    segments=['center_to_raw','raw_to_ready','ready_to_applied']
    out['dominant_by_frame']={m:sum(max(segments,key=lambda k:r[k])==m for r in selected) for m in segments}
    # Selection failures have an unbounded age at the end of simulation for this frame.
    t=[r.get('center_to_applied',np.inf) for r in rows]
    p95=np.quantile(t,.95,method='inverted_cdf')
    out['all_assigned_p95_including_unselected']=float(p95) if np.isfinite(p95) else None
    return out


def compare(a,b):
    ids=sorted(set(a)&set(b))
    selected=[i for i in ids if 'native_tick' in a[i] and 'native_tick' in b[i]]
    counts={'a_earlier_tick':0,'same_tick':0,'b_earlier_tick':0}
    a_ready=0;a_ready_earlier_tick=0;a_ready_same_tick=0;a_ready_later_tick=0
    delays=[]
    for i in selected:
        delta=a[i]['native_tick']-b[i]['native_tick']
        counts['a_earlier_tick' if delta<0 else 'b_earlier_tick' if delta>0 else 'same_tick']+=1
        ready_delta=a[i]['center_to_ready']-b[i]['center_to_ready']
        if ready_delta<0:
            a_ready+=1;a_ready_earlier_tick+=delta<0;a_ready_same_tick+=delta==0;a_ready_later_tick+=delta>0
        delays.append(delta)
    return dict(assigned=len(ids),joint_use=len(selected),a_only=sum('native_tick' in a[i] and 'native_tick' not in b[i] for i in ids),
                b_only=sum('native_tick' in b[i] and 'native_tick' not in a[i] for i in ids),**counts,
                a_ready_earlier=a_ready,a_ready_and_a_tick_earlier=a_ready_earlier_tick,a_ready_and_same_tick=a_ready_same_tick,
                a_ready_b_tick_earlier=a_ready_later_tick,tick_delta_hist={str(i):delays.count(i) for i in sorted(set(delays))})


def report(results):
    first=[]
    for arm in TYPES[:3]:
        v=results['pooled'][arm]
        cells=[v[key]['p95'] for key in ('center_to_raw','raw_to_ready','ready_to_poll','poll_to_applied','ready_to_applied','center_to_ready','center_to_applied')]
        first.append('| '+arm+' | '+str(v['selected'])+'/'+str(v['assigned'])+' | '+' | '.join(f'{x:.2f}' for x in cells)+' |')
    second=[]
    for a,b in combinations(TYPES[:3],2):
        group=results['comparisons'][a+'/'+b]
        for rid in ['all','1','2','3','4']:
            g=group[rid]
            n=g['joint_use']
            tick=lambda k:f'{g[k]} ({100*g[k]/n:.1f}%)'
            second.append('| '+a+' / '+b+' | '+rid+' | '+str(n)+' | '+' | '.join(tick(k) for k in ('a_earlier_tick','same_tick','b_earlier_tick'))+' |')
    desc=[]
    for arm in TYPES[:3]:
        r=results['pooled'][arm]; m=r['dominant_by_frame']
        desc.append(f"- {arm}: из {r['selected']} применённых кадров для {m['center_to_raw']} наибольшей была часть от центра экспозиции до доступного RAW, для {m['raw_to_ready']} — обработка до готовности RGB, для {m['ready_to_applied']} — ожидание и выдача команды после RGB. Для {r['missed_first_poll']} кадров контроллер пропустил хотя бы один уже наступивший опрос после готовности RGB.")
    ab=results['comparisons']['A/B-fast']['all']
    av=results['comparisons']['A/V-fast']['all']
    doc=f"""# От кадра до моторного такта в 36 прогонах Isaac Sim

Повторная реконструкция по событиям `frame`, `ready_host`, `poll_host`, `selected`, `applied_host` и часам физического симулятора. 4 одинаковых задания с зафиксированными seeds, 9 режимов на задание, по 60 кадров (ID 6–65). В том же физическом сценарии A, B и V записаны отдельными замкнутыми прогонами. Совпадают номер, номинальный центр и seed; позы и управляющие поправки в отдельных ветвях могли разойтись.

## Участки задержки

p95 — ближайшая порядковая статистика исходных интервалов в миллисекундах. Здесь объединены 240 назначенных кадров на режим. В столбцах с моторным событием знаменатель указан в «Применены». Каждый полный интервал рассчитан вычитанием времени центра из времени фактического применения. Сумма p95 отдельных этапов имеет другой смысл. Центр привязан к монотонному хосту как epoch + оптическое время центра, что в точности воспроизводит первичную методику. В JSON рядом приведён контроль с линейной интерполяцией двух наблюдений часов PhysX по обе стороны центра.

| Режим | Применены | Центр → RAW | RAW → готовность | Готовность → опрос | Опрос → применение | Готовность → применение | Центр → готовность | Центр → применение |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(first)}

{chr(10).join(desc)}

Для всех 36 прогонов маршрутные p95 от центра до RAW, от RAW до RGB, от центра до RGB и от центра до применения доставленных кадров независимо сверены с первичной сводкой. Тайминг учитывает работу на хосте симулятора и цикл управления, включая квантование выдачи. Физический Go2 не использовался.

## Сравнение тактов для одного и того же frame_id

Сравнивается целое значение tick контроллера, первый такт каждой записи имеет номер 0. Тик равен 20 мс времени симуляции. В знаменателе только frame_id, действительно использованные обеими ветвями. Пропуски и различия готовности включены отдельно в JSON.

| Пара | Маршрут | Кадров с применением в обеих ветвях | Первая ветвь раньше | Один такт | Вторая ветвь раньше |
|---|---|---:|---:|---:|---:|
{chr(10).join(second)}

У A результат RGB был готов раньше B-fast у {ab['a_ready_earlier']} из 240 frame_id. Из этих кадров раннее применение наблюдалось у {ab['a_ready_and_a_tick_earlier']}, а ещё {ab['a_ready_and_same_tick']} пришлись на общий с B-fast такт. В сравнении A с V-fast ранняя готовность наблюдалась у {av['a_ready_earlier']} кадров, более ранний такт — у {av['a_ready_and_a_tick_earlier']}.

Наблюдение более раннего такта относится к этой совокупности кадров и прогонов. Для приписывания разности некоторому входу требуется учитывать, что эти ветви имеют разное динамическое поведение, выдержки и конкуренцию за CPU. Результат сценария и качество изображения оцениваются отдельно.

[Все режимы, маршрутные показатели, разности и пропуски](results.json) · [Программа на NumPy](audit.py). Из каталога запустить `/home/robotics/controlr-rsi-repro/venv/bin/python -B audit.py`.
"""
    (HERE/'README.md').write_text(doc)


def main():
    expected=json.loads((EXP/'summary.json').read_text())['cases']['arms']
    raw={};stats={}
    for rid in range(1,5):
        raw[rid]={};stats[rid]={}
        for arm in TYPES:
            raw[rid][arm],stats[rid][arm]=read_case(rid,arm,expected)
    pooled={arm:aggregate([v for rid in raw for v in raw[rid][arm].values()]) for arm in TYPES}
    comparisons={}
    for a,b in combinations(TYPES[:3],2):
        out={str(i):compare(raw[i][a],raw[i][b]) for i in raw}
        combine=lambda arm:{(i,k):v for i in raw for k,v in raw[i][arm].items()}
        out['all']=compare(combine(a),combine(b));comparisons[a+'/'+b]=out
    witness=hashlib.sha256(json.dumps(expected,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    result=dict(primary_summary_arms_sha256=witness,routes=stats,pooled=pooled,comparisons=comparisons)
    (HERE/'results.json').write_text(json.dumps(result,indent=1,allow_nan=False)+'\n')
    report(result)


if __name__=='__main__':
    main()
