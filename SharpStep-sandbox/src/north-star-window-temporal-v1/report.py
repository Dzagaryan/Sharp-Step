"""Write the empirical exposure/postprocessing factorial and its acceptance decision."""
import json
from pathlib import Path
from statistics import mean
R=Path(__file__).resolve().parent
z=json.loads((R/"results.json").read_text())
tm=json.loads((R/"timing.json").read_text())["summary"]
w=z["windows"]["36"];other=z["windows"]["30"]
def f(x,n=3):return f"{x:.{n}f}".replace(".",",").replace("-","−")
def si(x,n=3):return f"{x:+.{n}f}".replace(".",",").replace("-","−")
def gain(m,metric,n=3):
    q=m[metric];ci=q["ci95"]
    return f"{si(q['mean'],n)} [{si(ci[0],n)}; {si(ci[1],n)}]"
def tkey(pre,post,band="all"):
    return tm[f"{pre}_{post}_{band}"]
def mm(pre,post,k,window=w):
    return window["methods"][pre+"_"+post][k]["mean"]
def row_stats(values):
    return (f(values["epe"]["mean"],4),f(100*values["retention"]["mean"],2),f(values["full"]["mean"],3),f(values["crop"]["mean"],3))
best=w["best_EPE_competitor"]; m=w["comparisons"][best]
scol={'S':'Сенсорное S','C_active':'S с полученным preview C','F2':'Постоянная GS2','F8':'Постоянная GS8'}
pcol={'raw':'Исходный RGB','photon':'Photon','temporal':'Причинная RGB-история','oracle':'Истинные позы и Z'}
gate=w["conservative_practical_gate"]
out=["# Как история двух кадров меняет результат выбора выдержки","",
     f"**Критерий совместной пользы PRE/POST {'пройден' if gate else 'не пройден'}.** На основном окне причинная сборка C_active+Temporal дала EPE {f(mm('C_active','temporal','epe'),4)} px при ширине 192. Сильнейший по средней EPE из десяти заранее заданных соперников — {best}, {f(w['methods'][best]['epe']['mean'],4)} px. Выигрыш кандидата {gain(m,'epe',4)} px, одновременная односторонняя нижняя граница {si(m['epe']['lower95_simultaneous40'],4)} при цели более +0,020. [Протокол](REGISTRATION.md) · [Все сравнения и интервалы](results.json)","",
     f"В каждой из 12 независимых инициализаций было по три физические траектории, на каждой — те же 18 принятых кадров GS2/GS8. Основное окно 36–47 получило шесть кадров прогрева, из которых фильтр сохраняет только последние два. Дополнительное 30–41 начинается с пустой истории. В основном окне трекинг поддержан на {w['supported_cases']}/36 исполнениях, {w['eligible']} допустимых ближних точек. В дополнительном — {other['supported_cases']}/36, {other['eligible']} точек. Интервалы неопределённости считаются по исходным состояниям. Каждому состоянию и каждому его манёвру отведён равный вес.","",
     "## Вклад до и после кадра","","В таблице положительное значение означает более низкую EPE, лучшее удержание или более высокий PSNR. Приведены обычные двусторонние 95% интервалы по состояниям. Удержание выражено в долях. Разность эффектов показывает, изменило ли добавление истории пользу preview.","",
     "| Окно | Изменение | Выигрыш EPE, px | Удержание | Полный PSNR, дБ | Crop8 PSNR, дБ |",
     "|---|---|---:|---:|---:|---:|"]
labels=[("pre_at_photon","C вместо S при Photon"),("pre_at_temporal","C вместо S при общей истории"),("post_at_S","История при S"),("post_at_C","История при C"),("interaction","Взаимодействие PRE и POST"),("together","C+история против S+Photon, фактическая пара")]
for win in (w,other):
    for k,desc in labels:
        eff=win["factorial"][k]
        out.append("| "+" | ".join([str(win['start'])+"–"+str(win['start']+11),desc,gain(eff,"epe",4),gain(eff,"retention",4),gain(eff,"full"),gain(eff,"crop")])+" |")
fact=w["factorial"]
out+=["",f"На основном окне добавление RGB-истории к C само по себе повысило полный PSNR на {f(fact['post_at_C']['full']['mean'])} дБ, а ошибка трекинга выросла на {f(-fact['post_at_C']['epe']['mean'],4)} px. Непосредственное совместное сравнение C+Temporal с исходной S+Photon даёт {si(fact['together']['full']['mean'])} дБ и выигрыш EPE {si(fact['together']['epe']['mean'],4)} px. Это измеренное сочетание на тех же траекториях.","","## Все контрольные линии на основном окне","",
      "| Выдержка | Обработка | EPE, px | Удержание, % | Полный PSNR, дБ | Crop8 PSNR, дБ |","|---|---|---:|---:|---:|---:|"]
for pre in scol:
    for post in pcol:
        out.append("| "+" | ".join([scol[pre],pcol[post],*row_stats(w["methods"][pre+"_"+post])])+" |")
out.append("| "+" | ".join(["Штатная GS8","Архивный сенсорный S-motion",*row_stats(w["methods"]["GS8_motion_photon"])])+" |")
out+=["","## Геометрическая диагностика и скорость","",
      f"При абсолютно известных позах и глубине та же смесь на расписании C достигает {f(mm('C_active','oracle','epe'),4)} px и {f(mm('C_active','oracle','full'))} дБ. Её выигрыш по EPE относительно сильнейшего зарегистрированного соперника {gain(w['oracle_vs_strongest'],'epe',4)} px. Это результат определённого обратного проектирования, маски окклюзий и весовой функции. Истинная геометрия используется только в этой диагностической строке. В основном кандидате обе карты выравнивания вычислялись из текущего и прошлого RGB.",
      "","| Расписание | Обработка | Число кадров | Полное raw→RGB, p50 / p95, мс | Добавка после Photon, p50 / p95, мс |",
      "|---|---|---:|---:|---:|"]
for pre in ("S","C_active"):
    for post in ("photon","temporal","oracle"):
        val=tkey(pre,post)
        def times(k):return f(val[k]["p50_ms"],2)+" / "+f(val[k]["p95_ms"],2)
        out.append(f"| {scol[pre]} | {pcol[post]} | {val['full']['n']} | {times('full')} | {times('after_photon')} |")
out+=["","Сервисное время измерено на CPU E27 с одним потоком OpenCV, полным чтением текущего raw и сохранённой историей. Считывание камеры, ожидание очереди и применение 12D привода в него не входят. Длительность каждой операции для каждого кадра и хеш повторно рассчитанного потока сохранены. [Измерения времени](timing.json)","",
      f"На 12 заранее назначенных положительных ветвях обе постоянные выдержки при причинном и идеальном выравнивании дали {z['same_shutter_legacy_frame_outputs']} побитово одинаковых кадров с исходным Fusion. На холодном старте каждый из четырёх временных фильтров возвращал штатный Photon для первого кадра. До первого различия выбора выдержки ветви S и C дали одинаковые RGB. Все опубликованные контрольные метрики прежнего оконного исследования воспроизведены на том же носителе. Изменение света, внешний STOP и обратная связь робота от обработанного результата в этот оптический опыт не вводились. [Хеши потоков, метрики и числители](scores/) · [Код обработки](temporal.py) · [Контрольные суммы](completed.sha256)",""]
(R/"README.md").write_text("\n".join(out))
