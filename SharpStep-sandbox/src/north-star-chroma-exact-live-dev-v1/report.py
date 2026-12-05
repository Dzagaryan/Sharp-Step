from pathlib import Path
import json
from statistics import median
R=Path(__file__).resolve().parent
read=lambda name:json.loads((R/name).read_text())
d=read("design.json");r=read("results.json");g=r["groups"];c=r["counts"]
n={"R8x":"GS8 RAW","C8x":"GS8 исходный C","CX8x":"GS8 ускоренный C"}
def f(v,k=3):return "—" if v is None else f"{v:.{k}f}".replace(".",",")
def delta(u,v):return None if u is None or v is None else u-v
def table(head,rows):return ["","| "+" | ".join(head)+" |","|"+"|".join(["---"]*len(head))+"|",*["| "+" | ".join(map(str,row))+" |" for row in rows]]
def qm(s,a,k):return g[s][a]["video"]["quality"]["available"][k]
L=["# Ускоренный точный C и реальная передача цветных кадров приводу Go2","",
  "Независимый малый повтор на двух ранее использованных стартовых состояниях acquisition-confirm-01 и 02. На каждом исполнены STOP и GO с фиксированной экспозицией 8 мс. "
  "Три новых физически исполненных режима внутри блоков запущены в случайном заранее заданном порядке. RAW, исходный C и ускоренный C получают реальные 24 подвыборки света, "
  "исходный шум и одну подготовку карты. Обе C включают точный Photon и восстановление цвета, а для быстрой вызывается запечатанный полный fast_chroma.apply. "
  "Робот Unitree Go2, 0,34 м/с, левый поворот, 200 Гц физика, 50 Гц настоящий актор, 384×216/30 Гц, исходный центр −6 мс.",
  "","## Качество, сцена и привод",""]
rows=[]
for a,name in n.items():
    v=g["stop"][a];x=v["video"];qual=x["quality"]["available"];w=g["go"][a]
    rows.append([name,f(qual["full_db"]),f(qual["crop_db"]),f(qual["epe"],5),f(None if qual["retention"] is None else 100*qual["retention"],2),
        f'{x["supported_windows"]}/{x["windows"]}',x["endpoint_observations"],f'{x["gray_equal"]}/204',f(v["common"]["p95"]),f(w["common"]["p95"]),f(x["observed_age_p95_ms"])])
L+=table(["Камера","Полный PSNR, дБ","Crop8 PSNR, дБ","EPE, px192","Удержание, %","Окна с опорами","Опоры в окнах","Кадры с точной яркостью RAW","Общий центр → привод STOP p95, мс","То же GO","Наблюдаемый центр → привод STOP"],rows)
L+=["","Полный и crop8 PSNR усреднены по всем 204 назначенным кадрам на вариант/материал. Для EPE использованы восемь непересекающихся 12-кадровых окон на состояние, усреднение по количеству видимых ближних треков; "
    "последние 6 кадров включены в PSNR. Перекрывающееся последнее окно 90…101 хранится отдельно. В метриках фактического потока после торможения отражена собственная траектория каждой системы."]
for kind in ("stop","go"):
    v=g[kind]["CX8x"]["video"];q=v["quality"];base=r["comparisons"][kind]["C8x/CX8x"]
    aa,bb=q["available"],q["raw"]
    L+=["",f"**{kind.upper()}**. На собственных физических кадрах ускоренный C повысил PSNR относительно их неизменённого RAW на "
       f"{f(aa['full_db']-bb['full_db'])} дБ, crop8 на {f(aa['crop_db']-bb['crop_db'])} дБ. При одной траектории яркость и результаты LK побитово согласованы. "
       f"По сравнению с исходным C выигрыш p95 общего возраста {f(base['gain_ms'])} мс. "
       f"Цена двух реализаций внутри POST {f(g[kind]['C8x']['stages']['raw_to_output']['p95'])} → {f(g[kind]['CX8x']['stages']['raw_to_output']['p95'])} мс."]
rows=[]
for aa,bb in d["contrasts"]:
    v=r["comparisons"]["stop"][aa+"/"+bb];w=r["comparisons"]["go"][aa+"/"+bb]
    rows.append([n[aa]+" → "+n[bb],f(qm("stop",bb,"full_db")-qm("stop",aa,"full_db")),f(qm("stop",bb,"crop_db")-qm("stop",aa,"crop_db")),
                f(v["video"]["shared_gain_epe"],6),v["video"]["shared_endpoints"],f(v["gain_ms"]),f(w["gain_ms"]),
                "/".join(str(v[i]) for i in ("earlier","same","later","unpaired")),f'{v["video"]["different_decisions"]}/{v["video"]["shared_decision_frames"]}'])
L+=table(["Первый → второй","ΔPSNR STOP","Δcrop8","Выигрыш EPE, только общая геометрия","Общие опоры","Выигрыш p95 STOP, мс","Выигрыш p95 GO, мс","Более ранний / тот же / позже / без пары, STOP","Разные решения на общих кадрах STOP"],rows)
L+=["","## Часы и физический ответ","",
    "Время по стадиям измерено в потоке обработки и монотонных часах физического контроллера. Отдельные p95 не складываются. Полный RGB сохранён также со стороны получившего его акторного процесса. "
    "Контроллер обрабатывает все пользующиеся одним моторным тактом пакеты; ниже отдельно считаются дополнительные пакеты в таких тактах и пропуски квитанций."]
rows=[]
for a,name in n.items():
    v=g["stop"][a];go=g["go"][a];x=v["video"];y=go["video"];st=v["stages"]
    rows.append([name,f(st["linear_to_raw"]["p95"]),f(st["raw_to_output"]["p95"]),f(st["color_after_filter"]["p95"]),f(st["output_to_decision"]["p95"]),
        f(st["final_to_publish"]["p95"]),f(st["publish_to_actor"]["p95"]),f'{v["in_period"]}/204',
        f'{x["pace_pass"]+y["pace_pass"]}/4',f'{v["timely"]}/2',f'{go["false"]}/2',x["extra_shared_slot"]+y["extra_shared_slot"],x["missing"]+y["missing"]])
L+=table(["Камера","Линейный → RAW","RAW → готовый","После Photon5","Готовый → решение","Поза → выдача","Выдача → привод","За 33,33 мс, STOP","Допуск реального времени","Вовремя STOP","Ложные GO","Дополнительные RGB в общем такте","Пропущено"],rows)
rows=[]
for route,b in d["assignments"]:
    for a,name in n.items():
        u=r["routes"][route]["arms"][a+"/stop"];j=u["stop"];q=u["quality"]["scores"]["available"]
        rows.append([route[-2:],name,u["first_red"],None if j is None else j["frame"],None if j is None else j["tick"],f(j["age_event_ms"],2) if j else "—",
            f(u["extra_cm"],2),u["last_safe"],f(u["omit_extra_cm"],2),f(q["full_db"]),f(q["epe"],5),u["quality"]["eligible"]])
L+=table(["Старт","Камера","Первый красный кадр","Первый STOP","Моторный такт","Сигнал → привод, мс","Доп. выкат, см","Последний безопасный такт","Выкат при пропуске, доп. см","PSNR f36…47","EPE f36…47","Опоры f36…47"],rows)
miss=[]
for route,b in d["assignments"]:
    for a,name in n.items():
        for kind in ("stop","go"):
            x=r["routes"][route]["arms"][a+"/"+kind]["pace"]
            if not x["eligible"]:miss.append(f"{route[-2:]} {name} {kind} ({', '.join(k for k,v in x['checks'].items() if not v)})")
states=[]
for route,branch in d["assignments"]:
    data=r["routes"][route]["arms"]
    ticks=[(data[a+"/stop"]["stop"] or {}).get("tick") for a in ("R8x","C8x","CX8x")]
    states.append(route[-2:]+" — "+"/".join("пропуск" if t is None else str(t) for t in ticks))
L+=["","Фактически записанный первый такт тормоза в порядке RAW / исходный C / быстрый C. "+", ".join(states)+"."]
L+=["","Допуск реального времени учитывает все назначенные такты, включая запуск. "
    +"Прошли "+str(c["streams"]-len(miss))+"/"+str(c["streams"])+". "+("Критерии нарушены в следующих назначениях: "+", ".join(miss)+"." if miss else ""),
    "",f"Независимая оптическая и моторная проверка охватила {c['streams']} потоков, {c['frames']} RGB, {c['acks']} фактических квитанций, {c['samples']} оптических подвыборок, "
    f"{c['post']} сверенных цифровых выходов и {c['actor']} записей 12D привода. Сопоставлены {c['calibrators']} ранее исполненных физических калибровок; "
    f"точные двойники движения подтверждены у {c['twins']}/{c['streams']}. Дефицит ближних точек в одном исходном предсобытийном окне и два повторно использованных старта ограничивают внешнюю статистическую интерпретацию.",
    "", "[Заранее зафиксированный протокол](REGISTRATION.md) · [Результаты](results.json) · [Покадровый контроль](scores) · [Независимое повторение](reproduce.sh) · [Исходная C](../north-star-directional-luma-optics-dev-v1/operators.py) · [Быстрая C](../north-star-chroma-exact-bench-v1/fast_chroma.py)"]
(R/"README.md").write_text("\n".join(L)+"\n")
