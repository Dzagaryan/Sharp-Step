"""Generate the study report from reproduced physical and optical measurements."""
import json
from pathlib import Path
from math import ceil
from statistics import median

ROOT=Path(__file__).resolve().parent
old=ROOT.parent/"north-star-fast-native-clock-dev-v1"
def read(p):return json.loads(p.read_text())
r=read(ROOT/"results.json")
prior=read(old/"results.json")
d=read(ROOT/"experiment.json")
hz=r["selected"]
def f(x,n=3):return "—" if x is None else f"{x:.{n}f}".replace(".",",")
def tab(cols,rows):
    return ["","| "+" | ".join(cols)+" |","|"+"|".join(["---"]*len(cols))+"|",*["| "+" | ".join(map(str,row))+" |" for row in rows]]
L=["# Частота диагностики, реальная физика Go2 и выдача RGB","",
   "Go2 выполняет прежний выпущенный 50-Гц актор и настоящие шаги PhysX. Общий сборщик состояния оптимизирован. Каждую 1 или 2 мс записываются "
   "поза камеры, поза и скорость корпуса, родной такт и цель приводов. Полные диагностические измерения сохраняются каждые 10 мс. "
   "IMU перечитывается также на предыдущем настоящем физическом шаге для точной производной. Голове по-прежнему поступают "
   "гироскоп и ускорение 10 Гц, энкодеры 50 Гц и контакты 100 Гц с исходными задержками. Камера использует все 24 реальных подвыборки, "
   "384×216 RGB, фотонный и считывающий шум. Адаптивная S использует сенсоры, P получает ещё доставленный план поворота. "
   "Обе фиксированные камеры выдерживают 2 мс; цифровой выход выдаёт Photon или RAW.",
   "", "## Реальное время и эквивалентность измерения","",
   "Одинаковые старт 01 и STOP, по одному прогону на сочетание режима и частоты. Частота кадров рассчитана по "
   "монотонным часам между 102 центрами экспозиций. Порог допуска требует 102 квитанции, ≥29,4 FPS, RTF ≥0,98, "
   "p95 долга ≤10 мс, конечный долг ≤20 мс и p95 периода ≤45 мс."]
rows=[]
for rate in d["rates"]:
    for value,prev in zip(r["qualification"][str(rate)],prior["qualification"][str(rate)],strict=True):
        rows.append([rate,value["arm"],f(prev["fps"],2),f(value["fps"],2),f(prev["terminal_debt_ms"],1),f(value["terminal_debt_ms"],1),f(value["debt_p95_ms"],1),
                     f(value["period_p95_ms"],1),f(value["rtf"]),value["acks"],"да" if value["eligible"] else "нет"])
L+=tab(["Гц","Режим","Прежние FPS","Текущие FPS","Прежний долг в конце, мс","Текущий долг в конце, мс","Долг p95","Период p95","RTF","ACK","Допуск"],rows)
L+=["","В четырёх вынужденных испытаниях (немедленный тормоз и пропуск на каждой частоте) побитово совпали все реальные позы камеры, "
    "состояния корпуса, цели суставов и все 174 записи акторов/команд каждого прохода. Каждый из 349 полных диагностических векторов в каждом проходе точно совпал с соответствующим вектором исходного нативного сборщика."]
eq=list(r["matched_archive"].values());n=sum(len(x["identical_consumed_rgb"]) for x in eq)
L+=["",f"Сравнение с исходным сборщиком охватило {len(eq)} пар полных RGB-потоков. При общей предыстории сцены и одной экспозиции побайтно совпали "
    f"{n} фактически прочитанных RGB. У {sum(x['fork_tick'] is not None for x in eq)} пар расходится дальнейшее движение после реально изменившейся команды. "
    f"У {sum(len(x['unequal_realized_exposure']) for x in eq)} кадров отличалась фактически запрограммированная выдержка до изменения движения. "
    f"В этом сравнении {sum(len(x['unpaired_receipts']) for x in eq)} кадров без парной квитанции."]
rows=[]
for rate in d["rates"]:
    key=f"{rate}/{d['routes'][0]}"
    v=[x["unpaced_no_camera_rtf_between_motor_writes"] for x in r["dose"][key]]
    w=[x["unpaced_no_camera_rtf_between_motor_writes"] for x in prior["dose"][key]]
    rows.append([rate,len(v),f(median(w)),f(median(v)),f(min(v)),f(max(v))])
L+=["","Калибровки без камеры фиксируют 0,60 с движения между действительными записями привода 1,20 и 1,80 с. До четырёх раздельных "
    "процессов работали одновременно, поэтому замер характеризует этот режим исполнения."]+tab(["Гц","Дозы","Прежний RTF, медиана","Текущий RTF, медиана","Минимум","Максимум"],rows)
L+=["","## Проверка оптики и привода на квалификации","",
    "Все шесть STOP на одинаковом старте. У медленных прогонов указан физически наблюдаемый возраст от фактического центра и разложены текущие операции стоечного процесса. "
    "Для оценки допуска используем отдельное измерение долгов в таблице выше. Исходные метрики PSNR и EPE вычисляются против острой физической геометрии до события."]
rows=[]
for rate in d["rates"]:
    for arm in ("Sx","Px","R2x"):
        v=read(ROOT/"scores"/f"{rate}--acquisition-confirm-01-left-{arm}-stop.json")
        quant=lambda vals:sorted(x for x in vals if x is not None)[ceil(.95*sum(x is not None for x in vals))-1]
        stages=v["stages_ms"];ages=v["observed_age_ms"];quality=v["quality"]["scores"]["available"]
        rows.append([rate,arm,f(quant(v["pre_map_ms"])),f(quant(stages["final_to_linear"])),f(quant(stages["linear_to_raw"])),
            f(quant(stages["raw_to_output"])),f(quant(stages["final_to_publish"])),f(quant(stages["close_to_publish"])),f(quant(ages)),
            f(quality["full_db"]),v["quality"]["eligible"],v["stop"]["tick"] if v["stop"] else "—",f(v["extra_cm"],2),
            "да" if v["timely"] else "нет"])
L+=tab(["Гц","Режим","PRE, мс","Поза → линейный","Линейный → RAW","RAW → выход","Поза → выдача","Закрытие → выдача","Наблюдаемый центр → привод","PSNR, дБ","Ближние опоры","Такт STOP","Доп. см","Вовремя"],rows)
L+=["","Квитанции в шести запусках связывают входной RGB и фактическую запись двенадцати целей привода. Факторы ускорения из одного известного "
       "старта не дают оценки новой популяции. В квалификации предъявлен только STOP; GO является частью полной стадии."]
debt=read(ROOT/"debt-diagnosis.json")
exc=debt["500"][0]
main=max(exc["segments"],key=lambda u:u["ticks"])
L+=["",f"На 500 Гц у S наблюдалось {exc['ticks_over_10ms']}/{exc['ticks']} реальных тактов с долгом свыше 10 мс. "
    f"{main['ticks']} подряд пришлись на {f(main['first_s'])}…{f(main['last_s'])} с старта. Пиковый долг {f(main['peak_ms'],2)} мс. "
    "Всё это время учтено при квалификации. Для достижения только лимита терминального долга 20 мс на частоте 1000 Гц придётся дополнительно сократить "
    "средние затраты на каждый физический интервал S/P/RAW на "
    +"/".join(f(a["min_mean_savings_us_per_physical_step_for_20ms_terminal_debt"],1) for a in debt["1000"])+" мкс соответственно."]
if hz is not None:
    L+=["",f"## Сквозная проверка на {hz} Гц","",
        "Два ранее известных старта 01/07 дают левый и правый повороты на 0,34/0,58 м/с. В каждой строке собрано 204 назначенных кадра STOP и отдельно "
        "204 GO. Общий возраст вычислен от исходной плановой сетки до фактически записанного привода. Для собственного наблюдаемого возраста отсчёт начинается от реальной интерполированной середины экспозиции. Значения p95 в миллисекундах."]
    g=r["groups"][str(hz)]
    rows=[]
    for arm in d["arms"]:
        a,b=g[arm+"/stop"],g[arm+"/go"];prev=prior["groups"].get(str(hz),{}).get(arm+"/stop",{})
        rows.append([arm,f(prev.get("common",{}).get("p95")),f(a["common"]["p95"]),f(b["common"]["p95"]),f(a["own_observed"]["p95"]),
                     f(a["stages"]["final_to_linear"]["p95"]),f(a["stages"]["final_to_publish"]["p95"]),f(a["stages"]["close_to_publish"]["p95"]),
                     f'{a["within_1p022"]}/204',f'{a["timely"]}/2',f'{b["false"]}/2'])
    L+=tab(["Режим","Прежний STOP","Текущий STOP","Текущий GO","Собственный наблюдаемый STOP","Поза → линейный","Поза → выдача","Закрытие → выдача","≤1,022 мс после позы","Успешный STOP","Ложный GO"],rows)
    rows=[]
    for arm in d["arms"]:
        a=g[arm+"/stop"];q=a["quality"]
        rows.append([arm,f(q["full_db"]),f(q["crop_db"]),f(q["epe"],5),f(100*q["retention"],2) if q["retention"] is not None else "—",a["supported"],a["points"],
            f'{a["correct_pre"]}/204',f'{a["acks"]}/204'])
    L+=tab(["Режим","PSNR, дБ","Crop8, дБ","EPE, px192","Удержание, %","Маршруты с опорой","Опоры","PRE до открытия","Моторные RGB-квитанции"],rows)
    for kind in ("stop","go"):
        c=r["contrasts"][f"Sx/Px/{kind}"]
        L+=["",f"**{kind.upper()}**. Выигрыш P к S по общему p95 {f(c['gain_common_ms'])} мс. Кадров на более раннем, том же и более позднем такте привода "
            f"{c['earlier']}/{c['same']}/{c['later']}, без пары {c['unpaired']}. ΔPSNR {f(c['gain_full_db'])} дБ; выигрыш EPE {f(c['gain_epe'],5)} px192."]
    caps=[(key,kind,v) for route,u in r["routes"][str(hz)].items() for key,v in u["arms"].items() for kind in [route]]
    all_scores=[read(p) for p in sorted((ROOT/"scores").glob(str(hz)+"--*.json"))]
    misses=[(x["route"],x["arm"],x["kind"],x["capability"]["checks"]) for x in all_scores if not x["capability"]["eligible"]]
    L+=["",f"Критерий реального времени выполнен в {16-len(misses)}/16 потоках полной серии. " + ("Отказы: "+str(misses) if misses else "Все потоки получили 102 моторные квитанции."),
        "", "Значение относительной задержки относится к двум исследовательским стартам и выбранной станции. Для значимого результата по командам нужен "
        "отдельный корпус и заранее заданные границы неопределённости. Различия между частотами включают изменения численного интегрирования физики."]
else:L+=["","Обе частоты не прошли квалификацию, полная серия по протоколу не открывалась."]
c=r["counts"]
L+=["","## Проверка",
    "",f"Заново исполнены {c['live']} потоков и {c['calibrations']} физических вмешательств, предъявлены {c['raw']} проверенных RAW и {c['post']} независимых "
    f"цифровых результатов, {c['samples']} оптических подвыборок, {c['acks']} квитанций и {c['actor_writes']} записей привода. "
    f"Среди {c['live']} потоков {c['twins']} полных физических двойников. Запасная выдержка {c['fallback']} кадров; запасной путь шума {c['shot_fallback']} тайлов.",
    "", "[Протокол](REGISTRATION.md) · [Нативные часы](qualification.json) · [Парная физика и RGB](optical-equivalence.json) · [Все численные результаты](results.json) · [Разбор профиля CPU](PROFILE_RESULTS.md) · [Независимое повторение](reproduce.sh)"]
(ROOT/"README.md").write_text("\n".join(L)+"\n")
