from pathlib import Path
import json
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
R=read(H/'results.json');D=read(H/'design.json');P=R['primary'];C=R['cases'];G=R['gate'];names=[c['route'] for c in D['clips']]
def fmt(v):return 'нет поддержки' if v is None else f'{v:.3f}'
x=P['ready-old_affine'];y=P['ready-new_affine']
T=['# Плотное назначение по RGB и управление относительно неизменной мировой цели','',
 f"В шести свежих семействах Go2 старое→плотное назначение с аффинным трекером дало {x['correct_and_in_33ms']}→{y['correct_and_in_33ms']}/360 точных и своевременно применённых координат **собственной выбранной точки**. Успешных стартов с новым назначением {G['new_reliable_count']}/6. p95 центр→реальное 12D {fmt(x['p95_common_ms'])}→{fmt(y['p95_common_ms'])} мс. Условия прироста ≥6, меньшего штрафа и неснижения числа успешных стартов вместе {'выполнены' if G['own_gain_six'] and G['own_lower_penalty'] and G['own_reliable_count_preserved'] else 'не выполнены'}.",
 '',f"Для одного неизменного номинального физического XYZ число точных в бюджете стало {x['nominal_act']['timely']}→{y['nominal_act']['timely']}/360; средняя горизонтальная ошибка направления при видимом общем луче {fmt(x['nominal_act']['yaw_deg'])}°→{fmt(y['nominal_act']['yaw_deg'])}°. Для прежней физической точки B из исходного RGB та же проверка дала {x['old_act']['timely']}→{y['old_act']['timely']}/360. Рабочая координата здесь проверяется против заданной мировой точки даже при выборе нового участка. Все эти цели заданы до последующих действий.",'',
 '| Сборка | Своя точка ≤1,5 px | Своя точка и 33,333 мс | Свой штраф у привода, px | Номинальный луч, видим / точен в бюджете | Старый луч B, видим / точен в бюджете | Угловая ошибка направления, номинальная / B, ° | p95, мс |',
 '|---|---:|---:|---:|---:|---:|---:|---:|']
for a,v in P.items():
    n=v['nominal_act'];b=v['old_act'];T.append(f"| {a} | {v['correct_at_use']}/360 | {v['correct_and_in_33ms']}/360 | {fmt(v['act_penalty'])} | {n['visible']} / {n['timely']} | {b['visible']} / {b['timely']} | {fmt(n['yaw_deg'])} / {fmt(b['yaw_deg'])} | {fmt(v['p95_common_ms'])} |")
T+=['','| Старт | Точные в бюджете на своей точке, old-LK / old-affine / new-LK / new-affine | Собственные XYZ affine разнесены, м | Сдвиг начального угла yaw/pitch, ° | Общий номинальный угол old/new affine, ° | Точный в бюджете старый луч B old/new, из 60 |','|---|---|---:|---|---|---|']
for n in names:
    rows=[C[n+'-'+a] for a in D['arms']];u,v=rows[1],rows[3];pa=R['pairs'][n]['ready-old_affine_vs_ready-new_affine'];angles=v['relative_old_initial_deg']
    T.append(f"| {n} | "+' / '.join(str(z['primary']['correct_and_in_33ms']) for z in rows)+f" | {fmt(pa['own_distance_m'])} | "+(' / '.join(fmt(i) for i in angles) if angles else 'нет назначения')+f" | {fmt(u['primary']['nominal_act']['yaw_deg'])} / {fmt(v['primary']['nominal_act']['yaw_deg'])} | {u['primary']['old_act']['timely']} / {v['primary']['old_act']['timely']} |")
increments=[C[n+'-ready-new_affine']['primary']['correct_and_in_33ms']-C[n+'-ready-old_affine']['primary']['correct_and_in_33ms'] for n in names]
distances=[R['pairs'][n]['ready-old_affine_vs_ready-new_affine']['own_distance_m'] for n in names];changed=[d for d in distances if d is not None and d>.0001]
T+=['',f"Прибавка точных в бюджете по шести независимым парам — {increments}. Новая цель расположена в ином мировом месте на {len(changed)}/6 стартов; разница между XYZ там {min(changed):.3f}–{max(changed):.3f} м. Старую и новую рабочие оценки головки B на общем луче считаем при видимом физическом центре. Поэтому видимый пиксель на геометрической границе может засчитаться здесь, даже когда локальная 5×5 не прошла более строгое определение собственного назначения.",'','### Парное сравнение и физическая проверка','']
for a,v in R['paired_inference'].items():
    for m in ('correct_and_in_33ms','act_penalty','nominal_yaw','nominal_timely','old_yaw','old_timely'):
        q=v[m]
        if q:T.append(f"- {a}, {m}: изменение в пользу плотного {fmt(q['mean'])} на маршрут, 95% bootstrap [{fmt(q['ci'][0])}; {fmt(q['ci'][1])}], направлений +/0 {q['positive']}/{q['zero']}.")
for a in D['arms']:
    z=[C[n+'-'+a] for n in names];T.append(f"- {a}: актор принял {sum(v['health']['primary_receipts'] for v in z)}/360 основных кадров. Временная квалификация {sum(v['health']['qualified'] for v in z)}/6, падений {sum(v['stability']['first_fall_s'] is not None for v in z)}/6. Локальная начальная 5×5 подтверждена у {sum(v['qualified'] for v in z)}/6.")
T+=['',f"Общие материальные номинальные XYZ совпали на всех парах: {G['all_6_nominal_same']}. Общий сопервичный допуск ухудшения горизонтального направления ≤0,10°: {G['nominal_yaw_noninferior']}, сохранение видимости по каждому: {G['nominal_visibility_preserved']}. Внутри 0,5 мс от самого быстрого соперника по общему p95: {G['within_half_ms_of_fastest']}.",'',
 'Цифры для своей цели и общего луча нельзя объединять в один показатель. Рабочий детектор получает только текущий настоящий ADC14/Photon; отдельный оценщик сравнивает мировой результат с реально принятыми RGB и применёнными 12D. Переход с угла на пиксельный участок происходит в первом назначении и может означать другое физическое место. Шесть семей — шесть независимых назначений, все отказы сохранены. Пять 12-кадровых блоков на проезд доступны для отдельной оптической сверки. Последовательности сырых/улучшенных кадров, фактические позы, физические лучи по своим назначенным местам, общий неизменяемый луч и предыдущая физическая точка представлены в results.json и scores/. Для воспроизведения ./reproduce.sh. Шесть нераскрытых ранее назначений прежней разреженной отвергнутой серии здесь не использованы.']
(H/'README.md').write_text('\n'.join(T)+'\n')
