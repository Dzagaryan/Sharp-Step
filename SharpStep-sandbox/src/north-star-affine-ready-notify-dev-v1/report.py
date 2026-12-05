import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
R=json.loads((H/'results.json').read_text())
D=json.loads((H/'design.json').read_text())
def f(a):
    return '∞/нет поддержки' if a is None else f'{a:.3f}'.replace('.',',')
p=R['totals']['primary'];g=R['gate'];ca=R['cases']
text=['# Удержание физического ориентира при обработке каждого нового RGB сразу после Photon','',
      f"Проверено {len(ca)} нативных проезда. В первичном сравнении по двум последним стартовым состояниям аффинная оценка после готовности кадра дала {p['ready-affine']['correct_and_in_33ms']}/240 координат в пределах 1,5 px и 33,333 мс против {p['poll-affine']['correct_and_in_33ms']}/240 при обновлении на моторном опросе. p95 от планового центра экспозиции до фактического 12D изменился с {f(p['poll-affine']['p95_common_ms'])} до {f(p['ready-affine']['p95_common_ms'])} мс. Предзарегистрированный составной порог {'пройден' if g['passed'] else 'не пройден'}.",'',
      'В каждом из четырёх запусков на двух состояниях требуется ≥57 из 60 достоверных и своевременных координат. Физика, камера, полученный шумный RGB, фильтр Photon и моторный актор настоящие внутри PhysX. Это повтор открытых симуляционных состояний, по два естественных прохода каждого, возможны различия времени доставки и последующей физики. На новых средах перенос не проверялся.','',
      '| Состояния | Вариант | EPE в центре / у мотора, px¹ | Отклонение взгляда, ° | Координата ≤1,5 px | Координата и ≤33,333 мс | p95 центр→12D, мс | p95 update / опрос→12D, мс |','|---|---|---:|---:|---:|---:|---:|---:|']
for group,name in [('primary','два последних'),('earlier','два ранних'),('all','все четыре')]:
    for a,v in R['totals'][group].items():
        text.append(f"| {name} | {a} | {f(v['center_penalty'])} / {f(v['act_penalty'])} | {f(v['act_aim_deg'])} | {v['correct_at_use']}/{v['n']} | {v['correct_and_in_33ms']}/{v['n']} | {f(v['p95_common_ms'])} | {f(v['p95_point_ms'])} / {f(v['p95_poll_to_applied_ms'])} |")
text+=['','¹ EPE с ограничением 8 px и штрафом 8 за потерю. Порог ошибки и EPE выражены в пикселях исходной широкой камеры 384×216, fx=220,8. Отклонение взгляда — физический горизонтальный угол между лучом к той же точке и заданным направлением.','',
      'На каждом проходе ранний обработчик использует тот же однопоточный POST worker CPU10, который после фильтра запаковал готовый RGB. Последовательный PointTracker видит собственную историю опубликованных изображений. Опрос 50 Гц читает только уже опубликованную координату, сохраняет ID и прежнюю yaw при отсутствии нового результата. На старой схеме опрос вызывает точный прежний обработчик. Обе стороны работают с одним набором выделенных ядер и без дополнительных подсказок.','',
      '| Старт и повтор | ready-affine точные в бюджете /60 | его p95, мс | первый изменённый такт 12D poll→ready-affine | сдвиг использования кадров в моторных тактах, по первым 60 |','|---|---:|---:|---:|---|']
for c in D['clips']:
    name=c['clip_id'];v=ca[name+'-ready-affine']['primary'];pair=R['pairs'][name]['poll-affine_vs_ready-affine'];k=pair['motors']['raw_actor']['first']
    text.append(f"| {name} | {v['correct_and_in_33ms']} | {f(v['p95_common_ms'])} | {k if k is not None else 'совпали все'} | "+', '.join(f"{i} т. × {n}" for i,n in pair['primary_tick_changes'].items())+' |')
text+=['','### Какие изменения доходят до привода','']
for label in ('poll-affine_vs_ready-affine','poll-lk_vs_ready-lk','ready-lk_vs_ready-affine'):
    rows=[g[label] for g in R['pairs'].values()]; n=sum(r['motors']['raw_actor']['n']>0 for r in rows)
    opp=sum(r['motors']['opposite_yaw_sign'] for r in rows); maxdelta=max(r['motors']['joint_target']['max_L2'] for r in rows)
    shifts={}
    for r in rows:
        for z,count in r['primary_tick_changes'].items():shifts[z]=shifts.get(z,0)+count
    desc=', '.join(f"{z} т. × {ct}" for z,ct in sorted(shifts.items(),key=lambda kv:int(kv[0])))
    text.append(f"- {label} — физически различные команды 12D в {n}/8 парах, максимальная L2-разность 12 целевых углов {f(maxdelta)} рад, различающийся знак yaw в {opp}/992 тактах. Сдвиги такта второго метода относительно первого по 480 плановым кадрам с общей квитанцией — {desc}.")
text+=['','### Доставка и квалификация','']
for a in D['arms']:
    rows=[v for k,v in ca.items() if k.endswith('-'+a)];good=sum(v['health']['qualified'] for v in rows);n=len(rows)
    text.append(f"- {a} — квалифицировано {good}/{n}, выбранных полных RGB {sum(v['health']['receipts'] for v in rows)}/{n*72}, вытеснений {sum(len(v['retired']) for v in rows)}, вычислено {sum(v['all72']['computed'] for v in rows)}/{n*72}, RTF {min(v['health']['rtf'] for v in rows):.4f}…{max(v['health']['rtf'] for v in rows):.4f}.")
m=p['ready-affine'];old=p['poll-affine'];lk=p['ready-lk']
text+=['',f"На первичных 240 ready-affine p95 обработчика {f(m['p95_point_ms'])} мс; исходный RGB→публикация координаты {f(m['p95_worker_publish_after_rgb_ms'])} мс; готовая координата→опрос {f(m['p95_result_available_to_poll_ms'])} мс. Разность общего p95 (poll-affine минус ready-affine) {f(old['p95_common_ms']-m['p95_common_ms'])} мс, аналогичная разность для ready-LK минус ready-affine {f(lk['p95_common_ms']-m['p95_common_ms'])} мс. Само попадание такого кадра в бюджет не измеряет индивидуальный срок полезной коррекции.",'',
      '### Физическая сверка и воспроизведение','',
      'Каждый 12D имеет отдельные issued/applied и frame_id вместе с выбранной yaw. Повторная независимая обработка проверяет все 24 интегрированные субпозы, исходную интенсивность, ADC14, шум, RAW, Photon, рабочий RGB, координаты, геометрию одной материальной поверхности, выбор актором, журнал фактически выданных/применённых суставов и полные часы. Более старые/невидимые/потерянные результаты учтены в полном знаменателе. В results.json сохранены покадровые типы потерь и по паре первый момент физического расхождения; scores/ и checked/ содержат одинаковые покадровые JSON. Для проверки запустите ./reproduce.sh. Чтобы повторить сами физические записи в другом пустом каталоге с тем же относительным расположением зависимостей, перенесите регистрационные файлы и программы, затем выполните python3 launch.py assignments.','',
      'Результаты критериев: '+', '.join(k+'='+str(v) for k,v in g.items())+'.']
(H/'README.md').write_text('\n'.join(text)+'\n')
