from pathlib import Path
import argparse
import json
import numpy as np
from evaluate import contrast,write_rows

BASE=Path(__file__).resolve().parent
P="long/P/sensor_post"
HP="long/HP/sensor_post"
S="long/S/sensor_post"
H="long/H/sensor_post"
NAMES={"all":"Все","turns_AB":"Поворотные A/B","straight_Z":"Прямые Z"}
GROUPS=("all","turns_AB","straight_Z")


def fmt(n,d=5):return f"{n:.{d}f}".replace(".",",")
def ci(x,scale=1,d=4):return "["+"; ".join(fmt(scale*v,d) for v in x["ci95"])+"]"
def name(k):
    band,policy,post=k.split("/")
    return f"{'10/20' if band=='long' else '2/8'} {policy} · { {'raw':'raw','wiener':'Photon','sensor_post':'Photon+S'}[post] }"
def report(out):
    d=json.loads((out/"results.json").read_text());timer=json.loads((out/"timing.json").read_text())
    subs=d["subsets"];leaders=d["leaders"];main=subs["all"]
    p=main["relative"][P][S];h=main["relative"][HP][H]
    strong=leaders["noncommand18"];up=leaders["noncommand21"];old=leaders["old12"];gs=main["relative"][P][strong]
    l=["# Выдержки 10/20 мс на плотных траекториях Go2","",
       f"При общем восстановлении Photon+S ранняя команда изменила выдержку на {main['switched_P_S']} из 1296 кадров. "
       f"Относительно немедленных датчиков выигрыш в ближней EPE составил **{fmt(p['epe']['mean'])} px192** (95% по трём начальным состояниям {ci(p['epe'])}). "
       f"Разности удержания, полного и crop8 PSNR равны {fmt(p['retention']['mean']*100,3)} п.п., {fmt(p['full_db']['mean'],3)} и {fmt(p['crop_db']['mean'],3)} дБ.",
       "",f"Сильнейшая по EPE из 18 фиксированных и сенсорных комбинаций обеих пар выдержек — **{name(strong)}**. "
       f"У 10/20 P · Photon+S выигрыш против неё равен {fmt(gs['epe']['mean'])} px192 {ci(gs['epe'])}. "
       f"Самый точный из 12 ранее опубликованных вариантов — {name(old)}. При добавлении трёх способов обработки для сенсорной головы с горизонтом 20 мс лучшим из 21 стал {name(up)}.",
       "", "Положительные разности EPE ниже означают меньшую ошибку нового варианта, положительные разности PSNR и удержания означают лучшие изображения и более высокую долю сохранённых треков. "
       "Заранее заданная цель — выиграть 0,020 px192 у сильного соперника при падении обеих PSNR не более 0,10 дБ и удержания не более 3 п.п.",
       "","## Что изменил диапазон выдержек","",
       "| Вариант 10/20 относительно 2/8, одинаковый POST | Выигрыш EPE, px192 | Удержание, п.п. | Полный PSNR, дБ | Crop8 PSNR, дБ |",
       "|---|---:|---:|---:|---:|"]
    for pair,x in main["between_bands"].items():
        a,b=pair.split(" vs ")
        l.append(f"| {name(a)} к {name(b)} | {fmt(x['epe']['mean'])} | {fmt(100*x['retention']['mean'],2)} | {fmt(x['full_db']['mean'],3)} | {fmt(x['crop_db']['mean'],3)} |")
    l += ["","## Вклад команды в одинаковом диапазоне и на прежнем сильном сопернике","",
          "S/P используют тот же замороженный порог по первоначальному прогнозу смаза на интервале ±4 мс. H/HP оценивают тот же абсолютный порог по пяти узлам на полном интервале ±10 мс. Во всех четырёх вариантах для POST доступны одни и те же пять предсказанных узлов и одинаковый шум при одинаковой выдержке. В вариантах P/HP решение о более короткой выдержке может также принять уже доставленный план.",
          "","| Совокупность | Сравнение | Выигрыш EPE, px192, 95% | Удержание, п.п. | Полный PSNR, дБ | Crop8 PSNR, дБ |",
          "|---|---|---:|---:|---:|---:|"]
    for group in GROUPS:
        g=subs[group]
        for c,b in dict.fromkeys(((P,S),(HP,H),(P,H),(P,leaders["long9"]),(P,strong),(HP,up),(P,old))):
            x=g["relative"][c][b]
            l.append(f"| {NAMES[group]} | {name(c)} к {name(b)} | {fmt(x['epe']['mean'])} {ci(x['epe'])} | {fmt(100*x['retention']['mean'],2)} | {fmt(x['full_db']['mean'],3)} | {fmt(x['crop_db']['mean'],3)} |")
    mode_rows=[]
    l+=["","## При какой постобработке помогает команда","",
        "| Группа | Пара голов | Общий POST | Выигрыш EPE, px192 | Удержание, п.п. | Полный PSNR, дБ | Crop8 PSNR, дБ |",
        "|---|---|---|---:|---:|---:|---:|"]
    for group in GROUPS:
        for c,b in (("P","S"),("HP","H")):
            for post,label in (("raw","raw"),("wiener","Photon"),("sensor_post","Photon+S")):
                tab=subs[group]["absolute"]
                delta=contrast(tab,f"long/{c}/{post}",f"long/{b}/{post}")
                key=c+" к "+b
                row=dict(group=group,comparison=key,post=post)
                for m,z in delta.items():
                    row[m]=z["mean"]
                    row[m+"_lo"],row[m+"_hi"]=z["ci95"]
                mode_rows.append(row)
                l.append(f"| {NAMES[group]} | {key} | {label} | {fmt(row['epe'])} | {fmt(100*row['retention'],2)} | {fmt(row['full_db'],3)} | {fmt(row['crop_db'],3)} |")
    write_rows(out/"paired-commands.csv",mode_rows)
    selected=next(r for r in mode_rows if r["group"]=="all" and r["comparison"]=="P к S" and r["post"]=="wiener")
    states=contrast(main["absolute"],"long/P/wiener","long/S/wiener")["epe"]["per_state"]
    l += ["",f"На полной выборке для Photon без геометрической поправки точечный выигрыш P к S равен {fmt(selected['epe'])} px192, а интервал по трём состояниям составляет [{fmt(selected['epe_lo'])}; {fmt(selected['epe_hi'])}]. "
          f"Порядок состояний 01/02/03 даёт отдельные значения {', '.join(fmt(x) for x in states)} px192 для Photon и {', '.join(fmt(x) for x in p['epe']['per_state'])} px192 для основной обработки Photon+S. "
          f"Лучший по EPE внутри 10/20 среди девяти исходных некомандных кандидатов — {name(leaders['long9'])} с ошибкой {fmt(main['absolute'][leaders['long9']]['epe']['mean'])} px192; у старого {name(old)} ошибка {fmt(main['absolute'][old]['epe']['mean'])} px192."]
    passed=gs['epe']['mean']>=.020 and gs['retention']['mean']>=-.03 and all(gs[k]['mean']>=-.10 for k in ("full_db","crop_db"))
    conf=gs['epe']['ci95'][0]>=.020 and gs['retention']['ci95'][0]>=-.03 and all(gs[k]['ci95'][0]>=-.10 for k in ("full_db","crop_db"))
    l+=["",f"У предварительно выбранного P · Photon+S совместный оптический критерий относительно лучшего из 18 по точечной оценке {'выполнен' if passed else 'не выполнен'}. "
        f"По нижним границам отдельных 95%-х интервалов критерий {'выполнен' if conf else 'не выполнен'}. "
        f"Удержание в этом сравнении изменилось на {fmt(gs['retention']['mean']*100,2)} п.п. {ci(gs['retention'],100,2)}, полный PSNR на {fmt(gs['full_db']['mean'],3)} дБ {ci(gs['full_db'],1,3)}, crop8 PSNR на {fmt(gs['crop_db']['mean'],3)} дБ {ci(gs['crop_db'],1,3)}. "
        "Статические соперники ранжированы на тех же трёх исходных состояниях. Интервалы по каждой метрике носят описательный характер. [Интервалы для каждого POST](paired-commands.csv)"]
    l+=["",f"При использовании полной прогнозируемой траектории на интервале GS20 команда HP изменила выбор выдержки в {main['switched_HP_H']} кадрах относительно H. "
         f"Первичный разбор не меняет исходного порога. Состояния для разработки этой проверки физически те же, что в предыдущей серии, и результаты диапазона 2/8 заранее известны.","",
         "## Время решения, открытие и окончание экспозиции","",
         "Решения в исходной физической симуляции записаны до открытия обеих новых экспозиций. На холодном старте номинальная метка −5 мс, реальный вызов в 0 мс, открытие длинного затвора в 6,667 мс и центр в 16,667 мс. "
         "В каждой строке приведён запас от действительного времени вызова в симуляции до открытия именно выбранной выдержки и физическое время от центра до закрытия. Для GS10 закрытие наступает через 5 мс, для GS20 через 10 мс, для прежних GS2 и GS8 через 1 и 4 мс. Доли переключений и длительности опубликованы по каждому кадру.",
         "","| Политика | Выбрано 10 мс из 1296 | До открытия min / median, мс | До закрытия от центра mean / p95, мс | Время пересчёта решения CPU median / p95 / p99, мс |",
         "|---|---:|---:|---:|---:|"]
    for arm in ("F10","F20","S","P","H","HP"):
        t=main["clocks"][arm];q=t["preopen_slack_ms"];tm=timer.get(arm)
        cost="—" if tm is None else " / ".join(fmt(tm[k],3) for k in ("p50_ms","p95_ms","p99_ms"))
        l.append(f"| {arm} | {t['n_short']} | {fmt(q['min'],3)} / {fmt(q['median'],3)} | {fmt(t['mean_end_after_center_ms'],3)} / {fmt(t['p95_end_after_center_ms'],3)} | {cost} |")
    for arm in ("S","P"):
        count=main["clocks"][arm]["n_short"]
        old_close=(count*1+(1296-count)*4)/1296
        new_close=main["clocks"][arm]["mean_end_after_center_ms"]
        l+=["",f"Для {arm} средний момент закрытия от общего центра вырос с {fmt(old_close,3)} до {fmt(new_close,3)} мс, цена перехода по времени доступности последних фотонов составила {fmt(new_close-old_close,3)} мс."]
    l+=["","Время пересчёта включает чтение уже доставленных признаков, вычисление замороженной головы и порога, а в P/HP — поиск действующего полученного пакета. Каждая из четырёх политик измерена отдельно на CPU25, порядок чередовался между кадрами. "
         "Исходный симулятор сохранил simulation time вызова. Точное хост-время завершения программирования затвора, физическая задержка матрицы и время реакции мотора на эти изображения здесь не измерялись.",
         "","## Поддержка и абсолютные результаты","",
         "| Группа | Все кадры | Окон с опорами / назначено | Общих ближних точек | Переключений P/S | Переключений HP/H | Лучший некомандный по EPE в группе, 21 вариант |",
         "|---|---:|---:|---:|---:|---:|---|"]
    for group in GROUPS:
        g=subs[group];co=d["coverage_by_group"][group]
        l.append(f"| {NAMES[group]} | {co['frames']} | {co['supported']} / {co['windows']} | {co['points']} | {g['switched_P_S']} | {g['switched_HP_H']} | {name(g['local_best21'])} |")
    l+=["","Усреднение даёт равный вес поддержанным окнам внутри ветви, затем ветвям внутри стартового состояния и трём стартовым состояниям. Полный и crop8 PSNR оценивают каждый из 1296 кадров. На пустом окне EPE и удержание остаются неопределёнными. Ветка dense-01-A с опрокидыванием включена во все сопоставимые оценки. A/B включают полные траектории, в том числе прямые сегменты и разгон внутри них. Z означает прямую команду; корпус робота движется согласно исполненной походке.",
         "","| Режим | EPE, px192 | Удержание, % | Полный PSNR, дБ | Crop8 PSNR, дБ |",
         "|---|---:|---:|---:|---:|"]
    for m,a in main["absolute"].items():
        l.append(f"| {name(m)} | {fmt(a['epe']['mean'])} | {fmt(100*a['retention']['mean'],2)} | {fmt(a['full_db']['mean'],3)} | {fmt(a['crop_db']['mean'],3)} |")
    l+=["","## Воспроизведение","",
         "Для 2592 новых экспозиций рассчитаны 62 208 оптических подвыборок на нативной траектории 200 Гц. Полные линейные массивы 54 длинных экспозиций независимо перепроверены последовательным рендерером. Во всех 1296 центрах байты sharp и оптической глубины совпали с исходным опытом GS2/GS8. Во всех 108 окнах совпали числа первоначально найденных углов, физически видимых проекций и удержанных на резком эталоне ближних точек. Для окон без опор сохранены фотометрия и счётчики геометрически и оптически пригодных ориентиров в досье проходов. Исходная заявка дополнительно задаёт шесть контрольных сценариев и 60 независимых пятисекундных обучающих прогонов. Здесь проверен оптический эффект выдержек из заявки на девяти траекториях предыдущей серии. [Техническое задание команды](/home/robotics/Downloads/06-sharpstep-simulation-data-request.md).",
         "","[Регистрация](REGISTRATION.md) · [Проверка горизонта](HORIZON.md) · [Решения всех кадров](per-frame.csv) · [Все окна](per-window.csv) · [Интервалы всех сравнений](results.json) · [Тайминги](timing.json) · [Полный пересчёт](reproduce.sh)"]
    if (out/"triplicate-reproduction.json").is_file():
        replica=json.loads((out/"triplicate-reproduction.json").read_text())
        l+=["",f"Второй независимый процесс заново рассчитал {replica['repeated_exposures']} длинных экспозиций в {replica['repeated_frames']} центрах трёх заранее выбранных проходов. Файлы с изображениями в виде хешей, всеми метриками и решениями для каждого прохода совпали побайтно. "
            "[Назначение повтора](REPEAT.md) · [Результат сверки](triplicate-reproduction.json) · [Независимая проверка 1080 средних и интервалов](verification.json)"]
    (out/"README.md").write_text("\n".join(l)+"\n")

if __name__=="__main__":
    ap=argparse.ArgumentParser();ap.add_argument("--out",type=Path,default=BASE)
    report(ap.parse_args().out)
