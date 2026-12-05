from pathlib import Path
import json
from math import ceil
ROOT=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
r=read(ROOT/"results.json");exp=read(ROOT/"experiment.json");rate=r["selected"];groups=r["groups"][str(rate)];cnt=r["counts"]
names={"Sx":"S · сенсоры","Px":"P · сенсоры и план","F2x":"GS2 + Photon","R2x":"GS2 RAW"}
fmt=lambda v,d=3:"—" if v is None else f"{v:.{d}f}".replace(".",",")
def table(lines,head,body):
    lines.extend(("", "| "+" | ".join(head)+" |", "|"+"|".join(["---"]*len(head))+"|"))
    for row in body:
        assert len(row)==len(head)
        lines.append("| "+" | ".join(map(str,row))+" |")
def q(v,p):
    a=sorted(v);return a[ceil(p*len(a))-1]
def values(vals):return fmt(min(vals),2)+"…"+fmt(max(vals),2)
def loadrow(hz,n,branch,arm,kind):return read(ROOT/"scores"/(str(hz)+"--"+"-".join((n,branch,arm,kind))+".json"))

first=exp["routes"][0]
lines=["# Реальный шаг PhysX и задержка полной камеры Go2","",
       f"На CPU-станции испытаны 1000, 500 и 200 Гц нативной физики с актором 50 Гц и полной камерой 384×216 при 30 кадрах/с. "
       f"По заранее зафиксированному правилу для полной серии выбран режим **{rate} Гц**. Два исходных движения — "
       "acquisition-confirm-01 (левый поворот, 0,34 м/с) и acquisition-confirm-07 (правый поворот). "
       "Динамические головы получают доставленные IMU, суставы и контакты, P дополнительно получает известный план поворота до съемки. "
       "Побайтно сохранены исходный свет, shot/read noise, обработка Photon и фактически потреблённый приводом RGB. "
       "Физический шаг во всех данных подтвержден собственными часами IMU и последовательностью действительных шагов PhysX.",
       "", "## Удерживает ли станция реальное время","",
       "Таблица квалификации включает по одному полному STOP на одинаковом стартовом состоянии 01. Долг означает разницу измеренного момента шага и момента, "
       "который следовал бы из планового монотонного начала. Для допуска нужны одновременно RTF ≥0,98, FPS ≥29,4, 102 квитанции, "
       "p95 долга ≤10 мс, конечное отставание ≤20 мс, p95 межкадрового периода ≤45 мс."]
tab=[]
for hz in exp["rates"]:
    for s in r["qualification"][str(hz)]:
        nat=s["native"]
        tab.append([hz,names[s["arm"]],nat["physics_samples"],nat["native_steps_per_actor"],fmt(s["rtf"]),fmt(s["fps"],2),
            fmt(s["debt_p95_ms"],2),fmt(s["terminal_debt_ms"],2),fmt(s["debt_max_ms"],2),fmt(s["period_p95_ms"],2),s["acks"],"да" if s["eligible"] else "нет"])
table(lines,["Гц","Камера","Реальные позы","Шагов на действие","RTF","FPS","Долг p95, мс","Долг в конце, мс","Пиковый долг, мс","Межкадровый p95, мс","ACK","Допуск"],tab)
lines+=["","### Что распределилось по завершённым физическим шагам","",
        "Оцениваем S первого состояния отдельно по кадрам 2 и 8 мс с реально выбранной экспозицией. Группа поступает, когда все используемые ею позы уже известны. "
        "Последний столбец даёт длительность от последней доступной физической позы экспозиции до готового линейного изображения. "
        "Нижележащий физический процесс при ускоренной сетке иной; поэтому сравнение частот описывает всю реализацию."]
tab=[]
for hz in exp["rates"]:
    v=loadrow(hz,first,"left","Sx","stop")
    for ms in (2,8):
        ids=[i for i,x in enumerate(v["programmed_ms"]) if x==ms]
        if not ids:continue
        avg=lambda k:sum(v[k][i] for i in ids)/len(ids)
        tab.append([hz,ms,len(ids),fmt(avg("groups_each"),2),fmt(avg("last_samples"),2),fmt(avg("closure_samples"),2),
                    fmt(q([v["stages_ms"]["final_to_linear"][i] for i in ids],.95))])
table(lines,["Гц","Выдержка, мс","Кадры","Групп в среднем","Отсчётов в последней непустой группе","Отсчётов на шаге закрытия","Последняя поза → линейный RGB p95, мс"],tab)
lines+=["", "Дополнительно в калибровках движение выполнялось без изображения и без привязки физики к настенным часам. "
        "Ниже отношение нативной длительности к настенной на общем интервале записанных команд 1,20…1,80 с. "
        "Четыре дозы исполнялись параллельно на других ядрах, поэтому этот диагностический замер служит оценке стоимости физики с записью, а не эквивалентным бенчмарком монопольной живой станции."]
tab=[]
for hz in exp["rates"]:
    ds=r["dose"][f"{hz}/{first}"]
    ratios=[item["unpaced_no_camera_rtf_between_motor_writes"] for item in ds]
    tab.append([hz,len(ratios),fmt(min(ratios)),fmt(q(ratios,.5)),fmt(max(ratios))])
table(lines,["Гц","Физические вмешательства","RTF min","Медиана","Максимум"],tab)
lines+=["",f"## Полная серия при {rate} Гц","",
        "p95 приведены в миллисекундах. При общем центре считаем возраст от исходной плановой сетки, при наблюдаемом — от физически наблюдавшейся середины "
        "экспозиции на собственных монотонных часах. В знаменателе каждый назначенный кадр, включая пропуски. Каждый результат ниже использует собственные часы "
        "и собственную физическую калибровку именно на выбранной частоте."]
tab=[];qual=[]
for arm in exp["arms"]:
    s=groups[arm+"/stop"];g=groups[arm+"/go"];qv=s["quality"]
    tab.append([names[arm],fmt(s["common"]["p95"]),fmt(g["common"]["p95"]),fmt(s["own"]["p95"]),fmt(s["own_observed"]["p95"]),
                fmt(s["stages"]["final_to_linear"]["p95"]),fmt(s["stages"]["final_to_publish"]["p95"]),fmt(s["stages"]["close_to_publish"]["p95"]),
                f"{s['within_1p022']}/{s['assigned']}",f"{s['in_period']}/{s['assigned']}",f"{s['timely']}/2",f"{g['false']}/2",
                "да" if s["all_paced"] and g["all_paced"] else "нет"])
    qual.append([names[arm],f"{s['supported']}/2",s["points"],fmt(qv["epe"],5),fmt(100*qv["retention"],2) if qv["retention"] is not None else "—",
                 fmt(qv["full_db"]),fmt(qv["crop_db"]),f"{s['correct_pre']}/{s['assigned']}",values(s["capability"]["fps"])])
table(lines,["Система","Общий центр → привод STOP","То же GO","Свой плановый центр → привод","Свой наблюдаемый центр → привод","Последняя поза → линейный RGB",
             "Последняя поза → публикация","Закрытие → публикация","За 1,022 мс от последней позы","За период до привода","Своевременный STOP","Ложный GO","Все потоки в допуске часов"],tab)
table(lines,["Система","Маршруты с ближней опорой","Опоры","EPE, px192","Удержание, %","Полный PSNR, дБ","Crop8 PSNR, дБ","PRE до открытия","Диапазон FPS на STOP"],qual)
tab=[]
for key,z in r["contrasts"].items():
    a,b,kind=key.split("/")
    if kind!="stop":continue
    tab.append([names[a]+" → "+names[b],fmt(z["gain_common_ms"]),fmt(r["contrasts"][f"{a}/{b}/go"]["gain_common_ms"]),
                fmt(z["gain_epe"],5),fmt(z["gain_full_db"]),fmt(z["gain_crop_db"]),fmt(100*z["retention_delta"],2) if z["retention_delta"] is not None else "—",
                " / ".join(str(z[k]) for k in ("earlier","same","later","unpaired"))])
table(lines,["Источник → цель","Выигрыш p95 STOP, мс","Выигрыш p95 GO, мс","Выигрыш EPE, px192","ΔPSNR полный, дБ","ΔPSNR crop8, дБ","Δ удержания, п.п.","Такт раньше / тот же / позже / пропуск, STOP"],tab)
tab=[]
for n,sub in r["routes"][str(rate)].items():
    for a in exp["arms"]:
        row=sub["arms"][a+"/stop"];br=row["stop"]
        tab.append([n,names[a],row["first_red"] if row["first_red"] is not None else "—",br["frame"] if br else "—",
                    br["tick"] if br else "—",fmt(br["age_event_ms"],2) if br else "—",fmt(row["extra_cm"],2),fmt(row["omit_extra_cm"],2),
                    row["last_safe"],"да" if row["timely"] else "нет"])
table(lines,["Маршрут","Камера","Первая красная подвыборка в кадре","STOP-кадр","Физический такт","Сигнал → привод, мс","Доп. выкат, см","При пропуске тормоза, см","Последний допустимый такт","Вовремя"],tab)
lines+=["","## Воспроизводимость","",
        f"Выполнены {cnt['live']} получающих изображения нативных проходов и {cnt['calibrations']} отдельных нативных задержек/подавлений торможения. "
        f"Проверены {cnt['frames']} назначенных кадров, {cnt['acks']} моторных квитанций, {cnt['actor_writes']} фактических 12D записей привода, "
        f"{cnt['samples']} физических подвыборок света, {cnt['linear']} линейных float64 и {cnt['raw']} шумных RGB, "
        f"{cnt['post']} независимо восстановленных выходов POST. Полный физический двойник из запущенных на той же частоте вмешательств подтвержден в "
        f"{cnt['twins']}/{cnt['live']} случаях. Резервная выдержка использована в {cnt['fallback']} кадрах, резервный путь фотонного шума в {cnt['shot_fallback']} тайлах.",
        "", "[Протокол до первого запуска](REGISTRATION.md) · [Реальные часы квалификации](qualification.json) · [Полный результат и калибровки](results.json) · "
        "[Покадровая проверка](scores) · [Независимая регенерация](reproduce.sh)"]
(ROOT/"README.md").write_text("\n".join(lines)+"\n")
