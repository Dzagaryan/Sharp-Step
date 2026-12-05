"""Summarize all initial assignments and their simulator ray witnesses."""
import json
from pathlib import Path
import numpy as np

H=Path(__file__).resolve().parent
r=json.loads((H/'results.json').read_text())
cases=r['cases'];tracks={}
for label in sorted(set(k.rsplit('-ready-',1)[0] for k in cases)):
    a,b=[cases[label+'-ready-'+m] for m in ('lk','affine')]
    tracks[label]=dict(materials=[a.get('surface'),b.get('surface')],both_assigned=a['assigned'] and b['assigned'])
    if a['assigned'] and b['assigned']:
        delta=float(np.linalg.norm(np.array(a['xyz'])-b['xyz']))
        tracks[label].update(xyz_difference_m=delta,same_first_rgb=a['camera_rgb_sha']==b['camera_rgb_sha'],same_xy=a['xy']==b['xy'])
cases_accepted=[x for x in cases.values() if x['assigned']]
full=sum(x.get('physx_ray',{}).get('agrees',False) for x in cases_accepted)
local=sum(x.get('physx_local',{}).get('agrees',False) for x in cases_accepted)
names=sorted(set(x['surface'] for x in cases_accepted))
z=[x['depth_m'] for x in cases_accepted]
summ=dict(independent_starts=6,technical_repeats=1,camera_streams=len(cases),assigned=r['assigned'],
   motor_ack=r['motor_ack'],static=r['static'],physx_camera_hits=full,physx_local_hits=local,surfaces=names,
   depth_range_m=[min(z),max(z)],max_optical_oracle_xyz_error_m=r['max_xyz_m'],paired=tracks)
(H/'summary.json').write_text(json.dumps(summ,sort_keys=True,indent=1)+'\n')
ss=['# Какой материальный ориентир выбрал регулятор','',
 f'В {r["assigned"]}/{len(cases)} потоках алгоритм выбрал точку по собственному первому доставленному RGB. Архив моторного RGB дал те же байты на {r["motor_ack"]} назначениях. Все грани помещения, неподвижные ограниченные объекты и фактически измеренное движущееся тело проверены независимым лучом. Число назначений на неподвижной поверхности — {r["static"]}/{len(cases)}. Найденные поверхности: {", ".join(names)}. Диапазон оптической глубины {min(z):.3f}–{max(z):.3f} м.','',
 f'Положение в мире совпало с внешним оптическим оценщиком с максимальной разностью {r["max_xyz_m"]:.3g} м. Предварительно требовалось совпадение попадания PhysX на 0,1 мм с нашим независимым пересечением. Полный луч из камеры подтвердил {full}/{len(cases)}, короткий луч у поверхности {local}/{len(cases)}. Физические запросы выполнялись после последней команды проезда. Они никогда не выбирали исходную 2D-точку. Чтобы проверить происхождение, сверены направление и начало полного PhysX-луча, последовательность готового Photon RGB, публикации координаты и фактического моторного опроса.', '',
 '| Состояние | Ориентир LK / affine | Начальный пиксель LK / affine | Оптическая Z LK / affine, м | Разница начальных 3D, м |',
 '|---|---|---|---:|---:|']
for k,v in tracks.items():
    a,b=[cases[k+'-ready-'+m] for m in ('lk','affine')]
    if not v['both_assigned']:
        ss.append(f'| {k} | {v["materials"]} | — | — | — |')
        continue
    ss.append(f'| {k} | {a["surface"]} / {b["surface"]} | {a["xy"]} / {b["xy"]} | {a["depth_m"]:.3f} / {b["depth_m"]:.3f} | {v["xyz_difference_m"]:.3g} |')
ss+=['','Шесть самостоятельных стартов показаны отдельно от повторения первого. Эта проверка описывает физический источник начальной 2D-задачи. Последующее удержание, потери, моторные задержки и результат управления оценивает основной проспективный эксперимент.','',
'Воспроизведение на архивном CPU: `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 taskset -c 31 /home/robotics/controlr-rsi-repro/venv/bin/python check.py /tmp/first-xyz.json`. Сравнить байты с `results.json`.']
(H/'README.md').write_text('\n'.join(ss)+'\n')
