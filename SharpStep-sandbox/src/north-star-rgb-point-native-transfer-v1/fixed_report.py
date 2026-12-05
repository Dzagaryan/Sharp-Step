"""Полные знаменатели по двум неизменяемым физическим XYZ и обеим старым политикам."""
import json
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
keys=('center_visible','initial_and_visible','local5_and_visible','both5_and_visible','one_neighbour','four_neighbours','four_enclose','rgb_correct')
def aggregate(sets,when):
    rr=[v[when] for s in sets for v in s['rows']];vals=[r['yaw_deg'] for r in rr if r['yaw_deg'] is not None]
    return dict(n=len(rr), **{k:sum(bool(r[k]) for r in rr) for k in keys},yaw_mean_deg=None if not vals else float(np.mean(vals)))
def report():
    inp=read(H/'fixed-rays.json');stats={}
    T=['# Неизменная точка в мире и возможность сопровождать её по соседнему RGB','',
       'На шести ранее пройденных состояниях целевой луч берётся один раз в центре экспозиции f0. Его XYZ остаётся общим для обеих моторных историй. Номинальный луч задан как (238,3;107,5) в исходном RGB. Штатный луч задан первоначальным углом, реально выбранным из изображения. Все последующие перекрытия, участки без текстуры и смешанные грани сохранены. Перспективные шесть новых стартов закрыты.','',
       '| Цель | Физическая запись | Часы | Видим центр | И начальная 5×5 | И текущая 5×5 | Обе 5×5 и центр | На грани ≥1 / ≥4 независимых соседей | ≥4 окружают исходный луч | RGB-гомография ≤1,5 px | Средний yaw к заданному направлению, ° |','|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for label in ('nominal','selected'):
        stats[label]={}
        for a in ('ready-lk','ready-affine'):
            group=[v[a][label] for v in inp.values()];other=[v['ready-lk' if a=='ready-affine' else 'ready-affine'][label] for v in inp.values()]
            assert all(np.linalg.norm(np.array(x['initial_xyz'])-y['initial_xyz'])<=1e-4 for x,y in zip(group,other))
            stats[label][a]={}
            for t in ('center','act'):
                m=aggregate(group,t);stats[label][a][t]=m
                T.append(f"| {label} | {a} | {t} | {m['center_visible']}/360 | {m['initial_and_visible']}/360 | {m['local5_and_visible']}/360 | {m['both5_and_visible']}/360 | {m['one_neighbour']} / {m['four_neighbours']} | {m['four_enclose']}/360 | {m['rgb_correct']}/360 | {m['yaw_mean_deg']:.3f} |")
            stats[label][a]['depth']={str(name):aggregate([v for v in group if (v['depth_m']<=2)==near],'act') for name,near in [('initial_depth_le_2m',True),('initial_depth_gt_2m',False)]}
    T+=['','Требование 95% от 360 означает минимум 342. Столбец «видим центр» — геометрический максимум идеального оценщика, который должен видеть саму точку. Проверка начального/текущего участка 5×5 — жёсткий дополнительный критерий однородности плоскости и материала. Её отказ не доказывает потерю самого центрального луча. Каждый столбец с соседями требует видимого центра и возможности использовать признаки той же мировой плоскости. Число ≥4 означает достаточный ранг для гомографии при истинных соответствиях. Охват означает интерполяцию в выпуклой оболочке. Эти величины условны на фиксированном окне ±11 px и собственном RGB каждого пройденного маршрута.','',
       '| Открытый старт | Цель | Исходная Z, м | Начальная плоскость 5×5 | Соседей той же грани / всего | Первичный центр при actual 12D /60 | Обе 5×5 и центр /60 | RGB-гомография точна у мотора /60 | Средний модуль yaw к общему лучу, LK / affine, ° |','|---|---|---:|---|---:|---:|---:|---:|---:|']
    for n,v in inp.items():
        for lab in stats:
            x=v['ready-affine'][lab];aa=aggregate([x],'act');ll=aggregate([v['ready-lk'][lab]],'act')
            T.append(f"| {n} | {lab} | {x['depth_m']:.3f} | {'да' if x['initial_5x5'] else 'нет'} | {x['initial_same_plane']} / {x['initial_all_features']} | {aa['center_visible']} | {aa['both5_and_visible']} | {aa['rgb_correct']} | {ll['yaw_mean_deg']:.3f} / {aa['yaw_mean_deg']:.3f} |")
    T+=['','Для собственных путей ready-affine, по исходной оптической глубине до 2 м или более 2 м:','']
    for lab in stats:
        for k,v in stats[lab]['ready-affine']['depth'].items():
            T.append(f"- {lab}, {k}: {v['center_visible']}/{v['n']} видимых центральных попаданий, {v['both5_and_visible']}/{v['n']} при строгих обеих 5×5, {v['four_neighbours']}/{v['n']} с четырьмя геометрическими соседями, {v['rgb_correct']}/{v['n']} точных RGB-гомографий на такте.")
    T+=['','Для пиксельного варианта реальные обнаруженные углы берутся в одном первом RGB, без истинных материалов. По непотерянным RGB-соответствиям используется одна заранее заданная локальная гомография при поддержке и охвате точки. Цель остаётся первоначальной; истинная геометрия используется только при подсчёте ошибки. Для решения такой альтернативы в живом контуре потребовались бы собственная очередь, время принятия и физические действия. Текущие результаты отвечают только за информацию в ранее собранных снимках и две исходные записи управления. Статусы видимости, XYZ, предполагаемые по RGB координаты, ошибки и углы у каждого кадра лежат в fixed-rays.json.']
    (H/'FIXED_RAY_RESULTS.md').write_text('\n'.join(T)+'\n')
    (H/'fixed-ray-summary.json').write_text(json.dumps(stats,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':report()
