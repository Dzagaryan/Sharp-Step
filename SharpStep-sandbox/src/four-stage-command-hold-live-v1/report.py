"""Keep canonical and fidelity-confirmed technical results separate."""
import json
from pathlib import Path
import numpy as np
from scipy.stats import t
H=Path(__file__).resolve().parent
primary=json.loads((H/'results.json').read_text());repeat=json.loads((H/'technical-evaluation/results.json').read_text())
arms=('A-now','A-hold','B-prefix')
def interval(values):
    if any(v is None for v in values):return None
    x=np.asarray(values);m=float(x.mean());p=float(t.ppf(.975,len(x)-1)*np.std(x,ddof=1)/np.sqrt(len(x)))
    return dict(mean=m,lo=m-p,hi=m+p)
def group(routes):
    out={};keys=next(iter(routes.values()))['arms']['A-now']['metrics']
    for name in arms:
        out[name]={k:interval([r['arms'][name]['metrics'][k] for r in routes.values()]) for k in keys}
    delta={}
    for base in ('A-now','B-prefix'):
        pair={}
        for k in keys:
            values=[]
            for r in routes.values():
                a=r['arms']['A-hold']['metrics'][k];b=r['arms'][base]['metrics'][k]
                values.append(None if a is None or b is None else a-b)
            pair[k]=interval(values)
        delta[base]=pair
    return dict(summary=out,hold_minus=delta)
alt={**primary['routes'],**repeat['routes']}
sensitivity=group(alt)
(H/'sensitivity.json').write_text(json.dumps(sensitivity,indent=2,allow_nan=False)+'\n')
def fmt(x,n=2):return '∞' if x is None else f'{x:.{n}f}'.replace('.',',')
def ci(iv,n=2,reverse=False):
    if iv is None or iv['mean'] is None:return 'не определён'
    a,b,c=iv['mean'],iv['lo'],iv['hi']
    if reverse:a,b,c=-a,-c,-b
    return f'{fmt(a,n)} [{fmt(b,n)}; {fmt(c,n)}]'
def table(routes):
    lines=[]
    for name in arms:
        rows=[v['arms'][name] for v in routes.values()]
        get=lambda k:[r['metrics'][k] for r in rows]
        avg=lambda k:float(np.mean(get(k))) if all(x is not None for x in get(k)) else None
        lines.append(f"| {name} | {sum(get('native_prepared'))}/{sum(len(r['own_late']['frames']) for r in rows)} | {fmt(avg('raw_to_rgb_p95'),3)} | {fmt(avg('rgb'),3)} | {fmt(avg('motor'),3)} | {sum(get('used'))} | {sum(get('timely_33'))} | {fmt(avg('full_db'),3)} | {fmt(avg('epe'),4)} | {fmt(avg('ret'))} |")
    return '\n'.join(lines)
head='| Сборка | Карты готовы к RAW | RAW → RGB, мс | Центр → RGB, мс | Центр → привод, мс | Применено | До 33,33 мс | PSNR, дБ | EPE, px192 | Удержание, % |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|'
h=primary['comparisons']['A-hold_minus_A-now'];q=sensitivity['hold_minus']['B-prefix']
out=f"""# Ранний расчёт движения по командам на действующем контуре Go2

Если удержать последнее фактически выданное значение команды и рассчитать карты на центре экспозиции, у командной камеры p95 после RAW сократился на **{ci(h['raw_to_rgb_p95'],3,True)} мс**. У четырёх новых состояний все 240 ранних карт оказались готовы к RAW; повторный обычный прогноз при поступлении тех же RAW и на тех же траекториях дал **240/240 побитово совпавших** конечных изображений. От центра кадра до применения приводом выигрыш составил **{ci(h['motor'],3,True)} мс**. Первый интервал показывает измеримое сокращение работы после RAW. Второй допускает оба направления эффекта. [Первичная серия](results.json)

Снимали восемь мс при построчном считывании 12 мс, 384×216, 30 FPS; все ветви использовали быстрый построчный симуляционный формирователь RAW. У A-now обычный прогноз по выданным командам корпуса и 12 суставов делается при RAW. A-hold получает те же входы, но ограничивает историю командами, поступившими к центру, и продолжает последний уровень нулевым порядком. Задача подготовки запускается на первом физическом тике в/после центра. В B-prefix добавлены настоящие IMU, энкодеры и контакты 50/50/50 Гц, фаза 0, доставка +0. Как только все пять фактически доставленных потоков покрывают центр, Б тоже может подготовить карты. Если к RAW её карты ещё не готовы, обработка запускается сразу по уже доставленным данным. Шум, 14-битный ADC, отображение яркости, четыре стадии и регулятор общие. Ранняя подготовка привязана к центру уже начавшейся экспозиции. [Протокол](DESIGN.md) · [Реализация](hold_camera.py)

## Все заранее назначенные 12 проездов

{head}
{table(primary['routes'])}

Строки времени показывают среднее четырёх маршрутных p95. В каждом проезде в первичный знаменатель вошли 60 ID (6–65), ни одна потеря не исключена. Б успела подготовить 220/240 карт; её подготовленный результат побитово совпал с обычным прогнозом при соответствующем RAW для всех 240 кадров. В одной физической ветви hold03-B-prefix скопилась очередь задач RAW. Например, в кадре 40 первая полоса была направлена на вычисление через 37,9 мс от центра и начала вычисляться через 1221,9 мс. Прошли существующие ворота станции 11/12 проездов. Этот случай сохранён. У него 30/60 кадров переданы приводу, поэтому конечная парная оценка первичного моторного p95 с Б отсутствует. [События полос hold03-B-prefix](cases/hold03-B-prefix/row-events.json)

В сравнении A-hold с A-now на собственных замкнутых траекториях ΔPSNR полного кадра составила {ci(h['full_db'],3)} дБ, crop8 {ci(h['crop_db'],3)} дБ, ΔEPE {ci(h['epe'],4)} px192, Δудержания {ci(h['ret'],3)} п.п. У сравнения было 658 одних и тех же ближних статических точек в 19/20 окон всех трёх ветвей. Предварительная обработка дала 97 своевременных моторных применений за 33,33 мс против 80 у обычной A. Отдельные физические ветви могут накапливать разное движение при ранней подаче RGB. При оценке проекта требуется ещё индивидуальный физический срок каждого действия. [Общий оценщик и квитанции 12D](score.py)

## Однократный технический повтор полной третьей тройки

После нарушения темпа повторили все три сборки hold03, параметры и критерии сохранены. Все три технических прогона прошли контроль станции. В повторной A-hold готовы 60/60 ранних карт и 59/60 побитово совпавших с её обычным поздним A на собственной траектории изображений; Б подготовила 59/60 и сохранила 60/60 обычных выходов. Следующая таблица относится к четырём семействам, в которой вся первичная тройка hold03 заменена её заранее ограниченным единственным техническим повтором. Первичные данные остаются в предыдущей таблице. [План повтора](technical.json) · [Результаты повторной тройки](technical-evaluation/results.json)

{head}
{table(alt)}

Относительно B-prefix чувствительность даёт A-hold выигрыш {ci(q['motor'],3,True)} мс по моторному p95 и {ci(q['rgb'],3,True)} мс до RGB. По полному PSNR разность A-hold−Б составила {ci(q['full_db'],3)} дБ, crop8 {ci(q['crop_db'],3)} дБ, EPE {ci(q['epe'],4)} px192, удержанию {ci(q['ret'],3)} п.п. Ни статистическая граница ускорения на 5 мс, ни абсолютный моторный p95 33,33 мс, ни совместные допуски качества к сильной Б не пройдены. В этой дополнительной таблице 677 общих опор в 19/20 окон. [Доверительные интервалы всех контрастов](sensitivity.json)

Для всех 864 кадров первичной серии и 216 кадров технического повтора поздний теневой рендер повторил линейное накопление по физическим позам каждой строки и движущегося объекта, ADC14, RAW, RS и POST. Независимая сборка оценки по журналу реального поступления всех входов восстановила каждый сохранённый twist и конечный RGB. Проверены и фактические RGB на входе регулятора, и физические команды всех двенадцати суставов. [864 покадровые проверки](shadow.json) · [216 проверок технического повтора](technical-evaluation/shadow.json)

Для воспроизведения выполнить в каталоге эксперимента:

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
py=/home/robotics/controlr-rsi-repro/venv/bin/python
"$py" launch.py
taskset -c 24-27 "$py" score.py
taskset -c 24-27 "$py" shadow.py
"$py" technical.py
"$py" prepare_technical_evaluation.py
taskset -c 24-27 "$py" score.py technical-evaluation
taskset -c 24-27 "$py" shadow.py technical-evaluation
"$py" report.py
```
"""
(H/'README.md').write_text(out)
