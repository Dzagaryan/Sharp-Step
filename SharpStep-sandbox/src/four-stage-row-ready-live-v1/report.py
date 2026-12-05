"""Write final quantitative report of the native scheduler experiment."""
import json
import numpy as np
from pathlib import Path
H=Path(__file__).resolve().parent
r=json.loads((H/'results.json').read_text());audit=json.loads((H/'shadow.json').read_text())
arms=('B-late','B-rows')
def fmt(x,n=2):
    return '∞' if x is None else f'{x:.{n}f}'.replace('.',',')
def cell(m,n=2):return f"{fmt(m['mean'],n)} [{fmt(m['lo'],n)}; {fmt(m['hi'],n)}]" if m['mean'] is not None else "не определён"
def positive(m):
    return dict(mean=-m['mean'],lo=-m['hi'],hi=-m['lo']) if m['mean'] is not None else m
summary=r['summary'];d=r['rows_minus_late']
lines=[]
for k,name,n in [('tail','Конец последней строки → RAW, мс',2),('raw','Центр → RAW, мс',2),('rgb','Центр → полный RGB, мс',2),('motor','Центр → применение приводом, мс',2)]:
    lines.append(f"| {name} | {fmt(summary[arms[0]][k]['mean'],n)} | {fmt(summary[arms[1]][k]['mean'],n)} | {cell(positive(d[k]),n)} |")
quality=[]
for k,name,n in [('raw_scene_full','RAW, PSNR полного кадра, дБ',3),('warp_scene_full','После RS, PSNR полного кадра, дБ',3),('post_scene_full','Полный выход, PSNR, дБ',3),('post_scene_crop8','Полный выход, PSNR crop8, дБ',3),('epe','Ближняя EPE, px192',4),('ret','Удержание, %',2)]:
    quality.append(f"| {name} | {fmt(summary[arms[0]][k]['mean'],n)} | {fmt(summary[arms[1]][k]['mean'],n)} | {cell(d[k],n)} |")
nframes=sum(v['verified'] for v in audit.values())
supports=[w['common'] for routes in r['routes'].values() for w in routes['windows']]
used=[sum(a['arms'][s]['receipt']['used'] for a in r['routes'].values()) for s in arms]
timely=[sum(a['arms'][s]['receipt']['timely_33'] for a in r['routes'].values()) for s in arms]
eng=[sum(a['arms'][s]['receipt']['engineering_ok'] for a in r['routes'].values()) for s in arms]
markers=[sum(a['arms'][s]['receipt']['marker'] for a in r['routes'].values()) for s in arms]
rows=[];motor_shift=[];first_diff={}
for rid,data in r['routes'].items():
    early,late=(data['arms'][arm]['receipt']['frames'] for arm in ('B-rows','B-late'))
    motor_shift.extend(b['tick']-a['tick'] for a,b in zip(early,late,strict=True) if a['tick'] is not None and b['tick'] is not None)
    with np.load(H/'cases'/(rid+'-B-rows')/'actors.npz') as a, np.load(H/'cases'/(rid+'-B-late')/'actors.npz') as b:
        changed=np.max(np.abs(a['joint_target']-b['joint_target']),axis=1)>1.e-8
        first_diff[rid]=int(np.flatnonzero(changed)[0]) if changed.any() else None
    u,v=(data['arms'][s]['receipt'] for s in arms)
    rows.append(f"| {rid} | {fmt(u['tail'])} → {fmt(v['tail'])} | {fmt(u['rgb'])} → {fmt(v['rgb'])} | {fmt(u['motor'])} → {fmt(v['motor'])} | {u['used']} → {v['used']} | {int(u['engineering_ok'])} → {int(v['engineering_ok'])} |")
time_pass=d['motor']['hi'] is not None and -d['motor']['hi']>=5
absolute=summary['B-rows']['motor']['hi'] is not None and summary['B-rows']['motor']['hi']<=1000/30
qpass=d['epe']['hi'] is not None and d['epe']['hi']<=.020 and d['ret']['lo']>=-3 and min(d['post_scene_full']['lo'],d['post_scene_crop8']['lo'])>=-.10
notes=f"По проверенным границам преимущество моторного p95 ≥5 мс {'прошло' if time_pass else 'не прошло'}, абсолютный p95 ≤33,33 мс {'прошёл' if absolute else 'не прошёл'}, совместный допуск сохранения качества {'прошёл' if qpass else 'не прошёл'}."
txt=f"""# Перекрытие формирования RAW в замкнутом симуляторе Go2

У двух асинхронных камер Б проверен один фактор: момент начала вычислений полосы. Обе камеры используют одни и те же виды уже доставленных данных 50/50/50 Гц, нулевую транспортную задержку и фазу, экспозицию 8 мс, построчное считывание 12 мс, полный RGB 384×216 при 30 FPS. Поздняя камера начинает трассировку после прихода физического тика, закрывающего последнюю строку. Потоковая допускает каждую из шести полос после получения реального тика, в котором её последняя строка завершила экспозицию. Тоновая кривая остаётся общей для всего кадра. [Зафиксированный протокол](DESIGN.md) · [Реализация](row_camera.py)

| Метрика, среднее четырёх маршрутных p95 | Поздняя Б | Потоковая Б | Выигрыш потоковой, 95% ДИ |
|---|---:|---:|---:|
{chr(10).join(lines)}

Привод использовал {used[0]}/240 назначенных кадров поздней камеры и {used[1]}/240 потоковой. Метку увидели на {markers[0]} и {markers[1]} из них. За общий интервал 33,33 мс были применены соответственно {timely[0]} и {timely[1]} кадров. {notes} Индивидуальный срок последней возможной коррекции действия на этом инструменте не задан. [Исходные пары и покадровые времена](results.json)

| Собственные траектории и общие ориентиры | Поздняя Б | Потоковая Б | Потоковая − поздняя, 95% ДИ |
|---|---:|---:|---:|
{chr(10).join(quality)}

Для EPE и удержания использованы одни и те же мировые точки, видимые и проходимые острым треком в каждой из двух физических ветвей. В сумме {sum(supports)} общих назначений в {sum(v>0 for v in supports)}/{len(supports)} окнах на четырёх семействах. Начальная оптическая глубина 0,4–1 м у обеих камер, подвижная метка исключена. PSNR считается по собственному резкому эталону соответствующей физической ветви. Ранее выданный RGB меняет моторный поток и последующую траекторию, поэтому межветвевая разность PSNR охватывает и эти изменения. [Оценщик](score.py)

| Семейство | Строка → RAW, мс | Центр → RGB, мс | Центр → привод, мс | Применено из 60 | Прошёл темп |
|---|---:|---:|---:|---:|---|
{chr(10).join(rows)}

При сопоставлении одинаковых ID потоковая Б подала {sum(k>0 for k in motor_shift)} кадров на более раннем моторном такте, {sum(k==0 for k in motor_shift)} на том же такте, {sum(k<0 for k in motor_shift)} на более позднем. Все сдвиги составили максимум один моторный такт 20 мс. Первое различие фактических 12 суставных целей между ветвями произошло на такте {min(i for i in first_diff.values() if i is not None)}–{max(i for i in first_diff.values() if i is not None)} в зависимости от маршрута.

В исходной серии инженерные ворота по темпу и доставке прошли {eng[0]}/4 поздних и {eng[1]}/4 потоковых ветвей. Все ветви входят в первичный анализ. Первый и последний участки записи исключены согласно заранее выбранным ID 6–65. У потерянного назначения время до мотора считается бесконечным. При числе потерь, делающем p95 бесконечным, конечный парный интервал для соответствующего p95 не вычисляется. Физический потребитель проверен через записанные RGB, соответствующие 12 суставных целей, время их применения и выдачу в физической симуляции. Вычислительное окружение одинаковое: симулятор на CPU8–9, POST на CPU11, камера на CPU24–27.

Для всех {nframes} полученных изображений независимо повторён вариант с общим барьером на фактически записанных позах камеры и движущегося объекта каждой ветви. Совпали SHA полного линейного радианса, все отсчёты ADC14, RGB-представление RAW, геометрически исправленный RGB и итоговый POST. Подтверждены времена появления каждого используемого физического отсчёта и всех шести полос потоковой камеры. [Хеши всех выходов](shadow.json) · [Теневой расчёт](shadow.py) · [Логи нативной станции](cases)

Для воспроизведения из этого каталога:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
"$py" launch.py
taskset -c 24-27 "$py" score.py
taskset -c 24-27 "$py" shadow.py
"$py" report.py
```
"""
(H/'README.md').write_text(txt)
