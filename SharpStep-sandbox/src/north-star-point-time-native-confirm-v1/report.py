from pathlib import Path
import json
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
D=read(H/'design.json');R=read(H/'results.json');P=R['primary'];C=R['cases'];names=[x['route'] for x in D['clips'] if not x['repeat']]
def f(x):return 'нет поддержки' if x is None else f'{x:.3f}'
a=P['ready-H'];g=P['ready-GI'];c=P['ready-GCI'];only=P['ready-C']
T=['# Перенос одной и той же RGB-точки к моменту управляющего действия Go2','',
   f"На шести новых состояниях из 360 запланированных кадров с ошибкой на приводе ≤1,5 wide px и возрастом ≤33,333 мс удержание последней координаты H дало {a['correct_and_in_33ms']}, гироскоп с межкадровым остатком GI — {g['correct_and_in_33ms']}, тот же прогноз с прошлыми командами GCI — {c['correct_and_in_33ms']}, перенос только по предыдущим командам C — {only['correct_and_in_33ms']}. Предварительный порог физического выигрыша GI против H {'пройден' if R['gate']['GI_minus_H']['passed'] else 'не пройден'}, добавления команд к GI {'пройден' if R['gate']['GCI_minus_GI']['passed'] else 'не пройден'}.",'',
   '| Система | Точных /360 | Точных вовремя /360 | Свой 12D EPE, px | На своём же пути без прогноза, px | Угловая ошибка взгляда, ° | p95 центр→12D, мс | p95 самой поправки, мс | ≥57 на стартах /6 |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
for a,v in P.items():
    T.append(f"| {a} | {v['correct_at_use']} | {v['correct_and_in_33ms']} | {f(v['act_penalty'])} | {f(v['raw_hold_act_penalty'])} | {f(v['act_aim_deg'])} | {f(v['p95_common_ms'])} | {f(v['predict_p95_ms'])} | {sum(C[n+'-'+a]['primary']['correct_and_in_33ms']>=57 for n in names)} |")
T+=['','Средний штраф EPE равен 8 px при недоставке/потере/неподтверждённой исходной поверхности, ограничен 8 px. Столбец без прогноза — диагностика исходной полученной координаты на новом физическом пути того же запуска. Четыре чистые физические ветви сравниваются отдельно, потому что новая yaw меняет последующее движение и фотографии.','',
      '| Независимая семья | Правильные в 33,333 мс из 60, H / GI / GCI / C | p95 H / GI / GCI / C, мс | Первоначально пригодная 5×5 у всех |','|---|---:|---|---|']
for n in names+[names[0]+'-repeat']:
    z=[C[n+'-'+a] for a in D['arms']]
    T.append(f"| {n} | "+' / '.join(str(v['primary']['correct_and_in_33ms']) for v in z)+' | '+' / '.join(f(v['primary']['p95_common_ms']) for v in z)+' | '+('да' if all(v['qualified_anchor'] for v in z) else 'нет')+' |')
T+=['','### Изменение на физически независимом старте','']
for name,m in R['paired'].items():
    for field,label in [('correct_and_in_33ms','дополнительные своевременные и точные кадры из 60'),('act_penalty','снижение штрафа, px'),('p95_common_ms','снижение p95, мс')]:
        v=m[field];T.append(f"- {name}, {label}: {f(v['mean'])}, 95% парный bootstrap [{f(v['ci'][0])}; {f(v['ci'][1])}], выигрыш/равенство {v['wins']}/{v['ties']} на {v['n']} семьях.")
T+=['','### Пришедшие сигналы и 12D','',
      'У H нет входов движения. GI считывает настоящий body gyro на такте и, когда возможна непрерывная связь двух истинно полученных RGB, оценивает оставшуюся скорость изображения. GCI добавляет только уже применённые vx и vy с единым предположением глубины 2 м и плечом камеры: вращение по-прежнему даёт IMU. C ведёт луч по уже применённым vx, vy и yaw без измерений IMU и межкадровой скорости. Штатная низкоуровневая походка у всех использует свои обычные сенсоры. Числа не характеризуют гипотезу об отказе от датчиков у всего робота.','',
      'Для каждого принятого RGB и будущего 12D независимая проверка сопоставила sensor callback с реальным измеренным gyro, командный callback с фактически применённым body_request, восстановила снимок обеих очередей по native и host времени и пересчитала те же причинные правила после полной обрезки всех поздних данных. Вход команды обязательно имеет более раннее применение и более раннюю доставку; текущая собственная команда не может быть входом. По готовому прогнозу заново сверены знак, yaw и суставы. После 28 физических проездов сохранены delivery.npz, реальные incoming/poll/predict/issued/applied и тракт RAW/Photon. Первая чисто импортная ошибка до загрузки Isaac описана в IMPORT_CORRECTION.md. Ни один физический исход не заменялся.','']
for a,v in P.items():
    z=[C[n+'-'+a] for n in names];r=R['repeat'][a]
    T.append(f"- {a}: получено {sum(x['health']['primary_receipts'] for x in z)}/360, временно квалифицировано {sum(x['health']['qualified'] for x in z)}/6, вытеснений на полном участке {sum(len(x['retired']) for x in z)}; возраст последней IMU/предыдущей команды p95 {f(v['most_recent_sensor_age']['p95'])} / {f(v['most_recent_command_age']['p95'])} мс. Естественный повтор изменил {r['different_RGB']}/72 RGB и {r['different_12D']}/124 фактических действий.")
T+=['','Интервал от фактического host-получения последнего пакета до использовавшего его моторного опроса у шести маршрутов:','']
for name,channel in [('ready-GI','gyro'),('ready-GCI','gyro'),('ready-GCI','command'),('ready-C','command')]:
    values=[C[n+'-'+name]['delivery_host_age'][channel]['p95_host_ms'] for n in names];values=[z for z in values if z is not None]
    if values:T.append(f"- {name} / {channel}: разброс маршрутных p95 {f(min(values))}…{f(max(values))} мс.")
T+=['',f"Центральный исходный мировой XYZ совпал у {sum(p['same_central_xyz'] for n in names for p in R['pairs'][n].values())}/36 пар новых состояний (квалификация площади 5×5 проверяется отдельно). Кадровые и моторные эффекты выделены на всех ID; сравнения не подменяют индивидуальные безопасные сроки D_i. Для самостоятельной проверки подписи и преобразования всех изображений/действий запустите ./reproduce.sh."]
(H/'README.md').write_text('\n'.join(T)+'\n')
