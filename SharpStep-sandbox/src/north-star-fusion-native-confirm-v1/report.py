from pathlib import Path
import json
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
D=read(H/'design.json');r=read(H/'results.json');g=r['operational_gate'];P=r['primary'];c=r['cases'];names=[z['route'] for z in D['clips'] if not z['repeat']]
def f(v):return 'нет' if v is None else f'{v:.3f}'
z=P['ready-fusion']
T=['# Замкнутое наведение с замороженными LK, local affine и fusion','',f"На {g['n_reliable']}/{len(names)} новых стартах ready-fusion выдал ≥57/60 точных координат на фактических 12D в пределах 33,333 мс; на всех новых кадрах {z['correct_and_in_33ms']}/{z['n']}, p95 {f(z['p95_common_ms'])} мс. Результаты рубежа для близких ориентиров в пять 12-кадровых окон по всем трём собственным физическим путям измеряет отдельный слепой оптический пакет north-star-fusion-prospective-near-optics-v1.",'','| Сборка | Точно на приводе | Точно и ≤33,33 мс | Штраф EPE центр / мотор, wide px | Угол взгляда, ° | p95 центр→12D, мс | p95 ready update, мс |','|---|---:|---:|---:|---:|---:|---:|']
for a,v in P.items():T.append(f"| {a} | {v['correct_at_use']}/{v['n']} | {v['correct_and_in_33ms']}/{v['n']} | {f(v['center_penalty'])} / {f(v['act_penalty'])} | {f(v['act_aim_deg'])} | {f(v['p95_common_ms'])} | {f(v['p95_point_ms'])} |")
T+=['','Штраф EPE ограничен 8 wide px, 8 px также получают недоступный/невалидный результат или неподтверждённый исходный 5×5. Ошибка самого наведения — геометрический горизонтальный угол на стороне наблюдаемой собственной материальной точки. Проезды каждого семейства независимо меняют последующую картинку после фактического действия.','','| Старт | Точных в бюджете из 60 LK / affine / fusion | Квалифицированная начальная плоскость | p95 fusion, мс | Пригодных по видимости fusion |','|---|---|---|---:|---:|']
for name in names+[names[0]+'-repeat']:
    rows=[c[name+'-'+a] for a in D['arms']];q=rows[-1]['primary']
    T.append(f"| {name} | "+' / '.join(str(v['primary']['correct_and_in_33ms']) for v in rows)+' | '+('да' if all(v['qualified_material'] for v in rows) else 'не у всех')+f" | {f(q['p95_common_ms'])} | {q['act_visible']}/60 |")
T+=['','### Парное сравнение по 12 независимым состояниям','']
for a,fields in r['paired_inference'].items():
    for k in ('act_penalty','act_aim_deg','correct_and_in_33ms'):
        v=fields[k];ci=v.get('ci')
        T.append(f"- {a} против fusion, {k}: прибавка качества {f(v['mean'])}, 95% bootstrap "+(f"[{f(ci[0])}; {f(ci[1])}]" if ci else 'нет')+f" по {v['n']} стартам. Положительное значение в пользу fusion.")
for a in D['arms']:
    z=[c[name+'-'+a] for name in names];rp=r['repeat'][a]
    T.append(f"- {a} — {sum(v['health']['primary_receipts'] for v in z)}/720 первичных RGB на приводе, {sum(v['health']['qualified'] for v in z)}/12 временно квалифицированных, падений {sum(v['stability']['first_s'] is not None for v in z)}/12. Повтор первой траектории изменил {rp['different_motors']}/124 моторных векторов и {rp['different_rgbs']}/72 RGB.")
T+=['',f"Разность общих p95 fusion минус быстрейший соперник {f(P['ready-fusion']['p95_common_ms']-min(P[a]['p95_common_ms'] for a in D['arms'][:2]))} мс. У {sum(v['image_assignment_identical'] for n in names for v in r['pairs'][n].values())}/36 первичных пар совпали исходный RGB-угол и центральный материал. Для каждой пары байтовая сверка RAW и улучшенного RGB завершена на всём физическом префиксе до первой отличающейся команды. Подробные различия суставов, видимость, потери, напряжение сроков и разбивка по хвосту доступны в results.json.",'','В основе эксперимента собственный готовый RGB 384×216 на живом Photon, выбор одного неизменного угла, параллельно видимые изображения двум frozen PointTracker во fusion и одна реально управляемая походка. Начальные ошибки назначения и физические потери не удалялись. Единица переноса — независимый маршрут, повтор первой тройки дан только как техническая проверка. Индивидуальные сроки здесь не измеряются. Пакет воспроизводится ./reproduce.sh.']
(H/'README.md').write_text('\n'.join(T)+'\n')
