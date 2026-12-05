"""Граница смены фактически доступного штатного угла при ограниченном начальном yaw."""
import json,sys
from pathlib import Path
import numpy as np
from selector_link import angles,cone
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def main(path):
    x=read(path);rows={};bands=[0.,.25,.5,1.]
    for r in x['rows']:
        old=r['old'];a=angles(old['xy']);metrics={}
        for limit in bands:
            candidates=[v for v in r['candidates'] if abs(angles(v['xy'])[0]-a[0])<=limit+1e-10]
            best=max(candidates,key=lambda v:(v['correct_timely_at_recorded_clock'],-abs(angles(v['xy'])[0]-a[0]),-abs(angles(v['xy'])[1]-a[1]),v['matches_old']))
            metrics[str(limit)]=dict(candidates=len(candidates),qualified=sum(v['qualified'] for v in candidates),optimistic_true_geometry=max(v['geometry_visible'] for v in candidates),best_accurate=max(v['tracker_correct'] for v in candidates),best_timely=best['correct_timely_at_recorded_clock'],gain=best['correct_timely_at_recorded_clock']-old['correct_timely_at_recorded_clock'],selected_optimistic_xy=best['xy'],initial_yaw_pitch_change_deg=(angles(best['xy'])-a).tolist(),old_frozen_cone_deg=cone(old['xy']))
        rows[r['route']]=dict(old=old['correct_timely_at_recorded_clock'],limits=metrics)
    by={str(l):{k:sum(r['limits'][str(l)][k] for r in rows.values()) for k in ('candidates','qualified','optimistic_true_geometry','best_accurate','best_timely','gain')} for l in bands}
    base=sum(r['old'] for r in rows.values());result=dict(branch='negative_development_admission',opened_new_physics=0,eligible_new_trajectories=24,original_affine_correct_timely=base,rows=rows,limits=by,denominator=360)
    return result
def report(x):
    dep=read(H.parent/'north-star-rgb-point-assignment-dev-v1'/'deploy.json')
    T=['# Предел выбора ориентира при заданной цене изменения направления','',
       f"Новый назначатель не прошёл пороги на разработочных и открытых проверочных данных. Все 24 предварительно назначенных замкнутых проезда остались закрыты. У новой сборки нет измерения сквозной задержки или физического действия на этих шести стартах. Незапущенные назначения сохранены в design.json. На шести ранее открытых движениях старый алгоритм ready-affine действительно дал {x['original_affine_correct_timely']}/360 точных координат в бюджете.",'',
       'Из первого реально полученного RGB каждого пройденного маршрута извлечены именно исходные (до 80) углы Shi–Tomasi, с исходной хроматической маской и разносом 6 px. Для всех оставшихся углов одинаковый аффинный трекер переигран на фактических RGB. Мир и запись привода в расчёте принадлежат прежнему назначению. Каждый счёт сравнен с собственным 3D и физическим тактом/часами из этой записи. Ретроспективно выбранный лучший угол знает все будущие ошибки, поэтому числа дают оптимистичный предел ограниченной библиотеки точек на зафиксированной траектории.','',
       '| Максимум изменения yaw первого луча | Допустимые углы на шести стартах | Углы с подтверждённым 5×5 | Максимум геометрически видимых /360 | Максимум точных у мотора /360 | Максимум точных в прежнем бюджете /360 | Прибавка к реальным 259 |',
       '|---|---:|---:|---:|---:|---:|---:|']
    for l,r in x['limits'].items():
        T.append(f"| {l}° | {r['candidates']} | {r['qualified']} | {r['optimistic_true_geometry']} | {r['best_accurate']} | {r['best_timely']} | +{r['gain']} |")
    T+=['','| Открытый старт | Штатный, точных в бюджете из 60 | Потолок при 0° / 0,25° / 0,5° / 1° | Выбранный идеальным критерием пиксель при 1° |','|---|---:|---|---|']
    for name,r in x['rows'].items():
        T.append(f"| {name} | {r['old']} | "+' / '.join(str(v['best_timely']) for v in r['limits'].values())+' | '+str(r['limits']['1.0']['selected_optimistic_xy'])+' |')
    top=x['limits']['1.0'];T+=['',f"В пределе 1° остались {360-top['best_timely']} из 360 недостигнутых наблюдений даже при знании будущего для выбора лучшего первоначального штатного угла. Это не предел плотного детектора или другой физической походки. Линия 0° сохраняет начальный горизонтальный угол, допускает прежнее изменение по вертикали до 4°; строка старого фактического назначения считает строго первоначальную точку. На полных 60 кадрах во всех шести состояниях повтор исходного кандидата полностью воспроизвёл архивные значения собственного 12D и точности на нём.",'',
       'В FIXED_RAY_RESULTS.md отдельно проверены две абсолютно неизменные 3D-цели в одних и тех же двух моторных историях, включая соседние признаки и геометрический предел. Список точек, материал, попиксельный исходный угол, максимальные результаты, SHA использованных исходных RGB/поз/фактических действий лежат в fallback-results.json, fallback-summary.json и архивном манифесте. Второй независимый пересчёт выполняет тот же полный обход другим процессом. Для воспроизведения используйте ./reproduce.sh. Поле зрения, цели, фиксированный физический путь и индивидуальное время коррекции имеют разные области применения; причинное изменение yaw/12D для нового назначения осталось непроверенным.']
    (H/'README.md').write_text('\n'.join(T)+'\n')
if __name__=='__main__':
    v=main(H/'fallback-results.json');f=H/'fallback-summary.json'
    if '--check' in sys.argv:assert v==read(f)
    else:f.write_text(json.dumps(v,indent=2)+'\n');report(v)
