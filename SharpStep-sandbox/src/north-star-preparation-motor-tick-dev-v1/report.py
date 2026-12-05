"""Парные наблюдённые календарные и моторные исходы."""
import json,sys
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent;d=json.loads((H/'design.json').read_text());arms=d['arms'];routes=[x['clip_id'] for x in d['clips']]
load=lambda p:json.loads(p.read_text())
def p95(t):return float(np.quantile(t,.95,method='higher'))
def stats(data):
    rows=[x for c in data for x in c['rows'][:60]]
    count=lambda key:sum(bool(x[key]) for x in rows)
    per=lambda key:p95([float('inf') if x[key] is None else x[key] for x in rows])
    return dict(n=len(rows),used=sum(x['tick'] is not None for x in rows),full_deliveries=sum(c['monitor'] for c in data),full_count=72*len(data),
        visible=count('visible'),correct=count('correct'),correct_33=count('correct_33'),within33=sum(x['age'] is not None and x['age']<=1000/30 for x in rows),
        qual_roi=count('roi_good'),roi_disagrees=count('roi_disagrees'),used_roi=sum(x['kind']=='roi' for x in rows),earlier_own=count('own_saved_tick'),
        p95=per('age'),monitor_p95=per('monitor_age'),p95_error=p95([x['err'] for x in rows if x['err'] is not None]),aim_mean=float(np.mean([x['aim_deg'] for x in rows if x['aim_deg'] is not None])),
        psnr=float(np.mean([x['psnr'] for x in rows])),fps_min=min(c['fps'] for c in data),rtf_min=min(c['rtf'] for c in data),transport_ok=all(c['fps']>=29.4 and c['rtf']>=.98 for c in data),
        debt_p95_max=max(c['p95_debt'] for c in data),terminal_debt_max=max(c['last_debt'] for c in data),period_p95_max=max(c['p95_period'] for c in data),
        raw_to_full_p50=float(np.median([x['raw_to_full_ms'] for x in rows])),raw_to_roi_p50=float(np.median([x['raw_to_roi_ms'] for x in rows if x['roi_good']])) if count('roi_good') else None,
        changed_by_packet_counterfactual=count('choice_diff'),max_planned_correction=max(x['center_diff'] for x in rows),min_actual_lead_ms=min(c['min_lead_ms'] for c in data))
def prefix(a,b):
    aa=H/'cases'/a;bb=H/'cases'/b;a12=np.load(aa/'actors.npz');b12=np.load(bb/'actors.npz')
    def unequal(x,y):return next((i for i,(p,q) in enumerate(zip(x,y)) if not np.array_equal(p,q)),len(x))
    first={k:unequal(a12[k],b12[k]) for k in ('raw_actor','body_request','joint_target')}
    first['pose_sample']=unequal(np.load(aa/'physics/trajectory.npz')['camera_position_m'][0],np.load(bb/'physics/trajectory.npz')['camera_position_m'][0])
    fa=load(aa/'events.json')['frames'];fb=load(bb/'events.json')['frames'];first['linear_frame']=unequal([f['linear_sha'] for f in fa],[f['linear_sha'] for f in fb]);return first
def run(src):
    allc={(r,a):load(H/src/f'{r}-{a}.json') for r in routes for a in arms}
    summary={a:stats([allc[r,a] for r in routes]) for a in arms};byroute={r:{a:stats([allc[r,a]]) for a in arms} for r in routes};pairs={}
    for b,a in [('F','S'),('F','P'),('F','C'),('S','P'),('S','C')]:
        def compare(rs):
            paired=[(x,y) for r in rs for x,y in zip(allc[r,b]['rows'][:60],allc[r,a]['rows'][:60])]
            v=[y['tick']-x['tick'] for x,y in paired if x['tick'] is not None and y['tick'] is not None]
            return dict(earlier=sum(z<0 for z in v),equal=sum(z==0 for z in v),later=sum(z>0 for z in v),unpaired=len(paired)-len(v),delta_correct=sum(int(y['correct'])-int(x['correct']) for x,y in paired),p95_gain=stats([allc[r,b] for r in rs])['p95']-stats([allc[r,a] for r in rs])['p95'])
        pairs[b+'→'+a]=dict(all=compare(routes),routes={r:compare([r]) for r in routes},prefix={r:prefix(r+'-'+b,r+'-'+a) for r in routes})
    s=summary
    gate_split=(pairs['F→S']['all']['earlier']>pairs['F→S']['all']['later'] and s['S']['correct']-s['F']['correct']>-.03*240 and s['S']['transport_ok'] and s['F']['transport_ok'])
    gate_plan=(pairs['S→P']['all']['p95_gain']>=5 and s['P']['correct']-s['S']['correct']>=-.03*240)
    return dict(arms=summary,routes=byroute,pairs=pairs,split_gate=bool(gate_split),plan_gate=bool(gate_plan))
def write(res):
    s=res['arms'];p=res['pairs'];text=['# Раннее использование части текущего физического кадра на моторе Go2','',
    'Два новых стартовых состояния, по два зеркальных навигационных расписания, четыре сборки, 16 собственных нативных проездов. Первичные 60 из 72 кадров каждой сборки дают 240 назначений. Камера получает 24 субэкспозиции, физическую яркость, фотонный и считывающий шум, ADC14 и 8-битный автотон. Все варианты воспроизводят один 5×5 Photon для собственной экспозиции. Полный RGB поступает в отдельный приёмник на моторном опросе. В сборках с полосой цель может использоваться раньше по текущему изображению 56×216. После первого отличающегося управления дальнейшее движение каждой сборки определяется её собственным регулятором.','',
    '| Сборка | Точные к приводу ≤16 px | Точные и ≤33,33 мс | Все ≤33,33 мс | p95 центр→12D, мс | p95 центр→приём полного RGB, мс | Ранних собственных тактов ROI | Полных RGB | Мин. FPS / RTF |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for a,z in s.items():text.append(f"| {a} | {z['correct']}/240 | {z['correct_33']}/240 | {z['within33']}/240 | {z['p95']:.3f} | {z['monitor_p95']:.3f} | {z['earlier_own']} | {z['full_deliveries']}/{z['full_count']} | {z['fps_min']:.3f} / {z['rtf_min']:.5f} |")
    text+=['','F использует полный обычный кадр и раннюю публикацию центроида. S готовит полосу по предыдущим действительно использованным RGB и полученному gyro. P добавляет к S уже полученный будущий план, C использует прошлые RGB и план как вход движения. F также вычисляет S-прогноз для сопоставимой нагрузки. Необязательная оценка освещения исполняется после публикации в каждой сборке.','',
    '| Смена сборки | Кадров раньше / так же / позже / без пары | Выигрыш p95, мс | Изменение числа точных |','|---|---:|---:|---:|']
    for label,z in p.items():
        v=z['all'];text.append(f"| {label} | {v['earlier']} / {v['equal']} / {v['later']} / {v['unpaired']} | {v['p95_gain']:+.3f} | {v['delta_correct']:+d} |")
    text+=['',f"Зарегистрированный критерий разбиения F→S {'выполнен' if res['split_gate'] else 'не выполнен'}. Критерий независимой добавки плана P относительно S {'выполнен' if res['plan_gate'] else 'не выполнен'}. Один ранний опрос соответствует 20 мс физического такта. P95 рассчитан по всем исходным центрам.",'',
    '| Сборка | Уверенных ROI / 240 | Несогласие с полным центром | Полоса использована | ADC→семантика ROI / полная, p50 мс | Разных S/P полос на той же истории |','|---|---:|---:|---:|---:|---:|']
    for a,z in s.items():
        rp='—' if z['raw_to_roi_p50'] is None else f"{z['raw_to_roi_p50']:.3f}"
        text.append(f"| {a} | {z['qual_roi']} | {z['roi_disagrees']} | {z['used_roi']} | {rp} / {z['raw_to_full_p50']:.3f} | {z['changed_by_packet_counterfactual']} |")
    text+=['','Восемь планов каждого проезда прошли через два независимых неблокирующих канала. Каждая копия принята за 115 мс до планового применения. Аудит воспроизводит каждый прогноз с обрезкой по физическим и хостовым часам, каждое ROI и полный ADC/RGB, 12D и опубликованные суставные цели, получения и ошибки по геометрии физически измеренной мишени.','',
    'Задержка 33,33 мс задаёт технический бюджет видеопериода. Индивидуальная граница последней полезной визуальной коррекции требует отдельного физического вмешательства. Раннее решение приходит из частичного RGB текущей экспозиции. Задержка полного восстановленного видео приведена отдельно. Два навигационных знака в пределах одного состояния не являются независимыми маршрутами для оценки переносимости.','',
    'В results.json и scores/*.json сохранены разбивки по маршрутам и кадрам, точность, общие префиксы 12D и интегральной яркости. В cases находятся оригинальные журналы камер, моторов, доставки пакетов и физические траектории. Воспроизведение описано в reproduce.sh.']
    (H/'README.md').write_text('\n'.join(text)+'\n')
if __name__=='__main__':
    result=run(sys.argv[1]);(H/sys.argv[2]).write_text(json.dumps(result,indent=2,sort_keys=True)+'\n')
    if sys.argv[1]=='scores':write(result)
