"""Create the route-level report only after the independent point-trace audit succeeds."""
from pathlib import Path
import json
import numpy as np
from report_values import HERE,CONTROLS,read
rep=read(HERE/'results.json');audit=read(HERE/'verification.json');assert audit['status']=='passed'
main=rep['primary']['all'];both=rep['both']['all']
m=main['sets']['all']['methods']
all_windows=both['sets']['all']['methods']
initial=m['inverse']['epe'];hold=m['inverse']['held_pct']
def table(vals):return '| '+' | '.join(map(str,vals))+' |'
def ci(r,nd=4):
    if r is None:return '—'
    f=lambda x:f'{x:+.{nd}f}'.replace('.',',')
    v=r['gain'];interval=r['interval']
    return f(v)+(f' [{f(interval[0])}, {f(interval[1])}]' if interval is not None else ' [один маршрут]')
def num(v,nd=3):return f'{v:.{nd}f}'.replace('.',',')
def name(v):return dict(inverse='Прежняя inverse gyro',photon='Photon',shuffled='Специалист с перемешанным полем при обучении',
                       rgb_inverse='Inverse RGB-only',deepgyro='Авторский DeepGyro',noisy='Шумный вход',sharp='Мгновенный эталон')[v]
def subset(r,s,c,k):return r['sets'][s]['methods'].get(c,{}).get(k)
L=['# Сопровождение точек после восстановления сильного смаза','',
f"В заранее назначенном повторении на {main['sets']['all']['n_units']} новых маршрутах и {main['sets']['all']['landmarks']} геометрически видимых точках средняя ошибка последнего кадра составила **{num(initial['candidate'],4)} px192** у специализированной сети и **{num(initial['control'],4)} px192** у прежней inverse. Снижение ошибки **{ci(initial)} px192**, рабочий порог +0,020. Удержание изменилось на **{ci(hold,2)} п.п.** Положительная разность для EPE означает меньшую ошибку у специалиста.",'',
f"Полное изображение на тех же последовательностях изменилось на {ci(m['inverse']['psnr'],3)} дБ относительно inverse и на {ci(m['photon']['psnr'],3)} дБ относительно Photon. Отдельный анализ 30 маршрутов по обоим окнам дал снижение конечной ошибки {ci(all_windows['inverse']['epe'])} px192 относительно inverse. Порог +0,020 {'входит в' if initial['interval'][0]<=.020<=initial['interval'][1] else 'лежит выше' if .020>initial['interval'][1] else 'лежит ниже'} 95%-го интервала первичного контраста. У {initial['positive']} маршрутов ошибка уменьшилась, у {initial['negative']} выросла, у {main['units']-initial['positive']-initial['negative']} совпала.",'',
'## Первичное сравнение','',
'Полный знаменатель включает все уголки на резком первом кадре, видимые по общей трёхмерной геометрии на всех 12 кадрах. Потерянная точка получает штраф 2 px192. Стартовая сцена служит единицей парного сравнения. Столбцы PSNR и EPE имеют независимо измеряемые цели.','',
table(['Контроль','Снижение EPE, px192 [95%]','Удержание, п.п. [95%]','Покадровый PSNR, дБ [95%]','PSNR после объединения MSE, дБ [95%]']),table(['---']*5)]
for comp in CONTROLS:
    d=m[comp];L.append(table([name(comp),ci(d['epe']),ci(d['held_pct'],2),ci(d.get('psnr'),3),ci(d.get('pooled_db'),3)]))
L+=['','## Насколько часто сеть действительно меняла изображение','',
f"В первичной выборке причинные ворота сработали в {main['strong_frames']}/{main['total_frames']} кадрах. В расширенной выборке из двух окон — в {both['strong_frames']}/{both['total_frames']}. На всех слабых кадрах специалист, его shuffled-контроль и inverse совпали побайтно. Ни одна граница группы не выбиралась по ошибке трекера. Каждое окно содержит 12 кадров; внутри каждой страты сначала усреднялись окна одного маршрута.",'',
table(['Выборка','Срабатывания на окно','Маршрутов / окон','Точек','Снижение EPE против inverse','Снижение EPE против shuffled','PSNR против inverse, дБ']),table(['---']*7)]
for stage,title in [('primary','Первичная'),('both','Оба окна')]:
    for strat in ['0','1-5','6-11','12','any']:
        row=rep[stage][strat];s=row['sets']['all']
        L.append(table([title,{'0':'0','1-5':'1–5','6-11':'6–11','12':'12','any':'хотя бы 1'}[strat],f"{s['n_units']} / {s['n_windows']}",s['landmarks'],ci(subset(row,'all','inverse','epe')),ci(subset(row,'all','shuffled','epe')),ci(subset(row,'all','inverse','psnr'),3)]))
L+=['','## Ближние ориентиры','',
'Порог 4 м используется как в предыдущей проверке компактной модели. При историческом пороге 1 м маска глубины задаётся ещё до отбора до 96 уголков. Строка «удержанные на sharp» воспроизводит прежний критерий north-star и может задавать существенно другую по трудности выборку. Первая строка 1 м сохраняет все геометрически видимые точки. Эти данные характеризуют локализацию точек; в опыте не выполнялись ни классификация препятствий, ни решение о торможении.','',
table(['Набор и глубина','Маршрутов / окон','Точек','EPE против inverse, px192','EPE против Photon, px192','Удержание против inverse, п.п.']),table(['---']*6)]
for st,title in [('primary','Первичная'),('both','Оба окна')]:
    row=rep[st]['all']
    for key,lab in [('near4','≤4 м'),('near1','≤1 м, видимые'),('near1_sharp','≤1 м, удержанные на sharp')]:
        ds=row['sets'][key]
        L.append(table([title+' '+lab,f"{ds['n_units']} / {ds['n_windows']}",ds['landmarks'],ci(subset(row,key,'inverse','epe')),ci(subset(row,key,'photon','epe')),ci(subset(row,key,'inverse','held_pct'),2)]))
L+=['','## Границы проверки','',
'Взяты первые 30 назначений независимого specialist-confirm, 0001–0030. Точное повторение использует кадры 38–49 на первых 15 и 98–109 на следующих 15. Затем для устойчивости обработано второе назначенное окно каждого маршрута. Два окна одного маршрута не удваивают число независимых стартов. Ни один из 720 кадров не входит в 10 оптических наблюдений основной серии того же маршрута. Это записанная физика Go2, три поверхности, пять двигательных профилей, общая синтетическая сцена. Для переноса на иные сцены и физические камеры нужна отдельная выборка.', '',
f"Независимая проверка восстановила геометрические проекции {audit['geometric_reprojections']} раз, проверила {audit['finite_predicted_2d_points']} численных двумерных наблюдений в LK и пересчитала {audit['group_effects']} групповых контрастов из координат точек. Потери, сильные входы, MSE каждого метода и ретенция на каждой ступени проверены по сохранённым массивам. Физику, экспозицию, порог и weights не перенастраивали.",'',
'[Регистрация](PROTOCOL.md) · [Сводные оценки и все страты](results.json) · [Независимая проверка](verification.json) · [Отдельные RGB](images/) · [Координаты и состояния точек](traces/) · [Данные окон](scores/) · [Алгоритм оценки](run.py) · [Пересчёт из точек](verify.py).']
(HERE/'README.md').write_text('\n'.join(L)+'\n')
