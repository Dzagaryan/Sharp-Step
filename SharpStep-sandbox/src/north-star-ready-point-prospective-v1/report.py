"""Читаемый отчёт по всем шести назначениям и отдельному повтору."""
from pathlib import Path
import json
H=Path(__file__).resolve().parent
D=json.loads((H/'design.json').read_text())
R=json.loads((H/'results.json').read_text());P=R['primary'];G=R['gate'];pairs=R['pairs'];C=R['cases'];effects=R['paired_inference']
def f(x):
    return 'нет поддержки' if x is None else f'{x:.3f}'.replace('.',',')
lk,af=[P[a] for a in D['arms']]
routes=[c['route'] for c in D['clips'] if not c['repeat']]
passed=sum(C[n+'-ready-affine']['primary']['correct_and_in_33ms']>=57 for n in routes)
T=['# Наведение на статическую точку по RGB на шести заранее назначенных новых стартах Go2','',
   f"На {passed}/6 новых стартов ready-affine дал не менее 57 из 60 координат с ошибкой ≤1,5 px у фактического привода и возрастом ≤33,333 мс. По всем назначениям ready-affine дал **{af['correct_and_in_33ms']}/360**, ready-LK **{lk['correct_and_in_33ms']}/360**. Общий p95 центр→12D составил {f(af['p95_common_ms'])} и {f(lk['p95_common_ms'])} мс соответственно. Предзарегистрированный составной критерий переноса {'пройден' if G['passed'] else 'не пройден'}.",'',
   '| Сборка | Геометрически видимо у мотора | Координата выдана и ≤1,5 px | Те же кадры в 33,333 мс | EPE в центре / у мотора, px со штрафом | Угловая ошибка взгляда, ° | p95 update, мс |',
   '|---|---:|---:|---:|---:|---:|---:|']
for arm,v in P.items():
    T.append(f"| {arm} | {v['act_visible']}/360 | {v['correct_at_use']}/360 | {v['correct_and_in_33ms']}/360 | {f(v['center_penalty'])} / {f(v['act_penalty'])} | {f(v['act_aim_deg'])} | {f(v['p95_point_ms'])} |")
T+=['','| Независимый старт | Материал начальных LK / affine | Точные в бюджете, LK / affine | p95, мс, LK / affine | Штраф EPE на приводе, px, LK / affine | Угловая ошибка °, LK / affine |','|---|---|---:|---:|---:|---:|']
def printrow(n):
    l,a=[C[n+'-'+tag] for tag in D['arms']];x,y=l['primary'],a['primary']
    mats=' / '.join(str(v['anchor']['material'])+('' if v['qualified_anchor'] else ' (непригодна)') if v['anchor'] else 'нет' for v in (l,a))
    return f"| {n} | {mats} | {x['correct_and_in_33ms']} / {y['correct_and_in_33ms']} | {f(x['p95_common_ms'])} / {f(y['p95_common_ms'])} | {f(x['act_penalty'])} / {f(y['act_penalty'])} | {f(x['act_aim_deg'])} / {f(y['act_aim_deg'])} |"
for n in routes:T.append(printrow(n))
T+=['','Единица парного анализа — старт. Каждый из шести имеет вес 1/6; повтор 01 не увеличивает размер выборки. Разности качества ниже положительны при улучшении аффинной сборки. Штраф EPE ограничен 8 px, отсутствующее или неподтверждённое наблюдение получает 8 px. Угловая ошибка направления считается там, где видна сама заданная материальная точка.','']
for key,unit in [('act_gain','px, снижение EPE у привода'),('center_gain','px, снижение EPE в момент экспозиции'),('aim_gain_deg','°, снижение отклонения взгляда'),('timely_gain_count','кадра из 60, прибавка числа точных в бюджете')]:
    v=effects[key];ci=v['ci95']
    if not ci: T.append(f"- {unit} — нет поддержанных пар.");continue
    T.append(f"- {unit} — среднее {f(v['mean'])}, 95% парный bootstrap по {v['n']} стартам [{f(ci[0])}; {f(ci[1])}], направлений +/−/0 {v['positive']}/{v['negative']}/{v['zero']}, двусторонний точный знаковый p={f(v['exact_two_sided'])}.")
T+=['','### Что помешало перенести покрытие','']
for key in routes:
    a=C[key+'-ready-affine'];q=a['anchor']
    if q is not None and not a['qualified_anchor']:
        T.append(f"В {key} оба метода выдали центр той же поверхности. Истинный луч для исходного пикселя {q['query']} подтверждён PhysX, однако локальная модель 5×5 не прошла зафиксированную проверку: максимальное отклонение от плоскости {f(q['plane_max_error_m']*1000)} мм при допуске 2 мм, размах глубины {f(q['depth_span_5x5'])} м. Все 60 кадров каждого метода получили штраф. Такая потеря характеризует назначение надёжного участка, а не исчезновение центрального пикселя из поля зрения.")
T.append('')
for a in D['arms']:
    items=[C[n+'-'+a] for n in routes];v=P[a];unqualified=sum(60 for g in items if not g['qualified_anchor'])
    # Disjoint categories relative to the original joint acceptance criterion.
    hidden=v['n']-v['act_visible']-unqualified;geometry_or_tracker=v['act_visible']-v['correct_at_use'];time=v['correct_at_use']-v['correct_and_in_33ms']
    T.append(f"- {a}, из {v['n']-v['correct_and_in_33ms']} недостигших совместного порога: {unqualified} с непригодным начальным участком, {hidden} без подтверждённой видимости первоначально пригодной опоры у привода, {geometry_or_tracker} с видимой опорой и непригодной либо неточной координатой, {time} точный кадр за пределом бюджета.")
T+=['','### Удержание, доставка и нативная физика','']
for a in D['arms']:
    z=[C[n+'-'+a] for n in routes]
    T.append(f"- {a} — на 360 первичных кадрах нет подтверждённой видимости у мотора в {sum(x['primary_without_visible_3D'] for x in z)}, трекер не дал координаты в {sum(x['primary_tracker_lost'] for x in z)}, восстановлений {sum(len(x['primary']['recover_ids']) for x in z)}. Мотор выбрал {sum(x['health']['primary_receipts'] for x in z)}/360 RGB, прошедших общую временную квалификацию {sum(x['health']['qualified'] for x in z)}/6. Учтены все старты.")
T+=['',f"У {sum(pairs[n]['same_initial_material_xyz'] for n in routes)}/6 пар RGB назначил одну подтверждённую материальную точку у обеих сборок. Фактические команды 12 суставов разошлись на {sum(pairs[n]['motors']['raw_actor']['n']>0 for n in routes)}/6 парах. Путь кадра хранит ID, время публикации координаты, выбранный моторный такт, yaw, issued/applied и сравниваемые с записью актёра углы. В каждом полном проезде 72 RGB и 124 моторных такта. Разницу в геометрически видимых точках, отказы трекера и все хвостовые кадры см. в cases и scores.",'',
      'Последний отдельный технический повтор первого состояния на новых естественных часах:','',
      '| Повтор | Материал LK / affine | Точные в бюджете, LK / affine | p95, мс, LK / affine | EPE, LK / affine | Угол, LK / affine |','|---|---|---:|---:|---:|---:|',printrow('prospective-01-repeat')]
for a in D['arms']:
    q=R['repeat'][a];T.append(f"- {a} — различных RGB внутри пары исходный/повтор {len(q['different_camera_frame_ids'])}/72, различающихся 12D {len(q['different_12D_ticks'])}/124.")
T+=['','### Область результата и воспроизведение','',
   'Камера 384×216, широкоугольная GS8, ADC14 и Photon 30 Гц, PhysX 200 Гц и физический актор Go2 50 Гц. Задача — удержание задаваемой по собственному RGB текстурной точки, без координаты мира или позы у живого трекера. Материальная проверка прежняя: статическая однородная плоскость 5×5, конечная грань, ближайший видимый слой, согласование аналитического луча. Терминальные физические raycast записаны только после последнего моторного такта. Индексы оптических материалов: 1 — пол, 2 — дальняя стена, 4/5 — левое/правое ограждение, 6 — прочие стены и потолок. Каждому назначению сохранены исходный материал и результат обоих лучей отдельно. Отдельный goal о near-track, превосходстве команд и индивидуальных сроках D_i этой проверкой не измерялся.','',
   'Проверка уникальности относится к открытым зарегистрированным данным: по независимой проверке 84 прежних runs/*/design.json ни один из 18 новых seed физики/сцены/мира и ни одна из 6 новых стартовых поз не повторились. Независимая физическая выборка состоит из шести состояний, поэтому интервалы ориентировочны и экстраполяция на другие камеры и траектории требует новых данных.','',
   'Для сверки подписей и вторичного расчёта из фактических физических траекторий запустите ./reproduce.sh. Машинные причины прохождения и отказа в results.json. Отдельное независимое сопоставление источника изображения и материальной грани, если приложено, находится в independent/ и подписано отдельно.']
(H/'README.md').write_text('\n'.join(T)+'\n')
