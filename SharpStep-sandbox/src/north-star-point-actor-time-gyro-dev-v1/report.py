import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
x=read(H/'primary/transfer.json');sel=read(H/'primary/selection.json')
def effect(d):
    d=np.array(d,float);g=np.random.default_rng(36111975);ci=np.quantile(d[g.integers(0,len(d),(20000,len(d)))].mean(1),[.025,.975])
    return dict(mean=float(d.mean()),interval=ci.tolist(),values=d.tolist())
res={'selection_on_four':sel,'sets':{}};T=['# Прогноз неизменной координаты готового кадра на момент 12D','',f"На четырёх разработочных маршрутах выбраны {sel['sensor']} из H/I/G/GI и {sel['sensor_command']} из GC/GCI. Выбор до шести открытых проверочных маршрутов хеширован. На каждой сборке используется собственный измеренный gyro корпуса Go2 и уже полученный собственный RGB. Фактический маршрут, момент приёма и выбранный ID во всех вариантах одни и те же.",'','| Исходная физика | Правило | Истинно точных у мотора /360 | Дополнительно в прежних часах /360 | Штраф EPE, wide px |','|---|---|---:|---:|---:|']
for a in ('ready-affine','ready-lk'):
    out={};names=list(x)
    for m in ('H','I','G','GI','GC','GCI'):
        z=[x[n][a]['stats'][m] for n in names];v=dict(good=sum(q['good'] for q in z),timely_previous=sum(q['timely_at_previous_clock'] for q in z),penalty=float(np.mean([q['penalty'] for q in z])),by_state=z);out[m]=v
        T.append(f"| {a} | {m} | {v['good']} | {v['timely_previous']} | {v['penalty']:.3f} |")
    paired={}
    for key,m,n in [('sensor_vs_hold',sel['sensor'],'H'),('command_vs_sensor',sel['sensor_command'],sel['sensor'])]:
        u=[x[k][a]['stats'][m] for k in names];v=[x[k][a]['stats'][n] for k in names]
        paired[key]=dict(correct=effect([p['good']-q['good'] for p,q in zip(u,v)]),penalty=effect([q['penalty']-p['penalty'] for p,q in zip(u,v)]))
    res['sets'][a]=dict(totals=out,paired=paired)
T+=['','H — последняя известная координата. I — причинная скорость по двум изображениям. G — вращение луча по реально доступной 200-Гц IMU. GI — G и оптический остаток между двумя кадрами. GC — преобразование луча по gyro и фактически применённой поступательной команде со стабильной гипотезой глубины 2 м. GCI — GC и межкадровый остаток. Никому не подаётся истинная поза, глубина конкретной опоры или следующие кадры. Факт предыдущего хода и truncation-тест с удалением всех недоступных IMU/команд проверены у каждого оценённого frame_id.','',
      '| Маршрут, физика ready-affine | Источник точен /60 | Мотор H | Мотор GI | Мотор GCI |','|---|---:|---:|---:|---:|']
for n,r in x.items():
    g=r['ready-affine'];T.append(f"| {n} | {g['source_correct']} | {g['stats']['H']['good']} | {g['stats']['GI']['good']} | {g['stats']['GCI']['good']} |")
T+=['','Знаменатели включают отказ назначения 03 и любые геометрические промахи. Условия правильно восстановленного XYZ в начале остались прежними. Средние и интервалы по шести состояниям, дополнительные исходные/рабочие позы и сохранённые отказы доступны в results.json, первичные собственные выходы для каждого кадра в primary/transfer.json.','']
for a,group in res['sets'].items():
    for name,v in group['paired'].items():
        y=v['penalty'];T.append(f"- {a}, {name}: снижение штрафа {y['mean']:.4f} px, 95% парный bootstrap [{y['interval'][0]:.4f}; {y['interval'][1]:.4f}].")
T+=['','Время применения альтернатив сохранено от первоначального контроллера. Для проверки собственной вычислительной цены и того, удерживает ли GO2 точку на изменённой походке, потребуется отдельное замкнутое испытание. Для повторной сверки запустите ./reproduce.sh.']
(H/'results.json').write_text(json.dumps(res,indent=2)+'\n');(H/'README.md').write_text('\n'.join(T)+'\n')
