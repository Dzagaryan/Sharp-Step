"""Readable report for the preregistered fixed-shutter comparisons."""
from math import ceil
import json
from pathlib import Path
root=Path(__file__).resolve().parent
read=lambda p:json.loads(p.read_text())
d=read(root/"design.json")
r=read(root/"results.json")
groups=r["groups"];counts=r["counts"]
names={"Sx":"S, адаптивная + Photon","F2x":"GS2 + Photon","F8x":"GS8 + Photon","R2x":"GS2 RAW","R8x":"GS8 RAW"}
def fmt(x,n=3):return "—" if x is None else f"{x:.{n}f}".replace(".",",")
def q95(a):
    values=sorted(float("inf") if x is None else x for x in a)
    return values[ceil(.95*len(values))-1]
def delta(a,b):return None if a is None or b is None else a-b
def table(lines,headers,rows):
    lines.extend(("", "| "+" | ".join(headers)+" |","|"+"|".join(["---"]*len(headers))+"|"))
    for row in rows:
        assert len(row)==len(headers)
        lines.append("| "+" | ".join(str(v) for v in row)+" |")

lines=["# Сколько времени реально выигрывает фиксированный короткий затвор","",
       "Два ранее исследованных состояния Go2, acquisition-confirm-01 и 02. Оба маршрута выполняют левый поворот на скорости 0,34 м/с, с разными начальными позами, текстурой и фазой сигнала. "
       "Каждая из пяти сборок прошла STOP и GO на каждом состоянии. Полный RGB действительно сформирован из 24 причинных поз, зашумлён, "
       "подан тому же детектору и передан контроллеру на 50 Гц. Все варианты получают одинаковую сенсорную историю; при одинаковой выдержке RAW и Photon подготовили одинаковые геометрические карты до экспозиции.",
       "", "## От кадра до привода","",
       "Первичная метрика — p95 по всем 204 плановым кадрам STOP на сборку, от общего планового центра до записи реально использовавшего кадр 12D актора. "
       "Свой центр у всех сдвинут на −6 мс. Доли быстрого отбора относятся к выдаче полного изображения в буфер до привода. "
       "Граница в 1,022 мс ранее вычислена для идеализированной GS2 на 12 состояниях."]
rows=[]
for a,label in names.items():
    s=groups["stop"][a];go=groups["go"][a]
    rows.append([label,fmt(s["common"]["p95"]),fmt(go["common"]["p95"]),fmt(s["own"]["p95"]),
        fmt(s["stages"]["close_to_publish"]["p95"]),fmt(s["stages"]["final_to_publish"]["p95"]),
        f"{s['within_1p022']}/{s['assigned']}",f"{s['within6']}/{s['assigned']}",f"{s['in_period']}/{s['assigned']}",
        f"{s['timely']}/2",f"{go['false']}/2"])
table(lines,["Сборка","Общий центр → привод STOP, мс","То же GO, мс","Свой центр → привод STOP, мс","Закрытие → публикация, мс",
             "Последняя поза → публикация, мс","Выдано за ≤1,022 мс от последней позы","За ≤6 мс","Привод за ≤33,33 мс от общего центра","Вовремя STOP","Ложные GO"],rows)
lines+=["", "Положительное значение выигрыша означает уменьшение задержки или ошибки на целевой сборке. В последнем столбце "
        "сравниваются такты того же frame_id в двух полноценных исполнениях физики."]
rows=[]
for pair,v in r["comparisons"]["stop"].items():
    ref,test=pair.split("/")
    a=groups["stop"][ref]["quality"]["available"];b=groups["stop"][test]["quality"]["available"]
    diff=[]
    for n,branch in d["assignments"]:
        ar,br=[read(root/"scores"/("-".join((n,branch,i,"stop"))+".json")) for i in (ref,test)]
        diff.append(q95(ar["common_age_ms"])-q95(br["common_age_ms"]))
    rows.append([names[ref]+" → "+names[test],fmt(v["gain_ms"]),fmt(r["comparisons"]["go"][pair]["gain_ms"]), " / ".join(fmt(i) for i in diff),
        fmt(delta(a["epe"],b["epe"]),5),fmt(100*delta(b["retention"],a["retention"]),2) if b["retention"] is not None else "—",
        fmt(b["full_db"]-a["full_db"]),fmt(b["crop_db"]-a["crop_db"]), " / ".join(str(v[x]) for x in ("earlier","same","later","unpaired"))])
table(lines,["Источник → цель","Δp95 STOP, мс","Δp95 GO, мс","Δp95 по 01 / 02, мс","Выигрыш EPE, px192","Удержание, п.п.",
             "ΔPSNR полный, дБ","ΔPSNR crop8, дБ","Такт раньше / тот же / позже / пропуск, STOP"],rows)
s=groups["stop"]["Sx"]
lines+=["", f"Для выигрыша в 5 мс на этих двух состояниях требуется общий p95 не более {fmt(s['common']['p95']-5)} мс "
        f"против {fmt(s['common']['p95'])} мс у запущенной рядом адаптивной S. На полной предшествующей выборке из 12 состояний, включая эти два, идеализированный предел "
        "11,875 мс получен при мгновенной готовности RGB после последней позы и замороженных часах привода. Данный пилот измеряет часы заново и включает реальный счёт света, шум, детектор, публикацию и привод.",
        "", "## Качество, подготовка и задержки по стадиям","",
        "При общей геометрии EPE и удержание усредняются по наблюдаемым ближним трекам в окне f36…47. Полный и crop8 PSNR включают оба состояния. "
        "Все задержки по стадиям — p95 в миллисекундах; отдельные процентили нельзя складывать."]
rows=[]
for a,label in names.items():
    g=groups["stop"][a];q=g["quality"]["available"];st=g["stages"]
    rows.append([label,f"{g['supported']}/2",g["points"],fmt(q["epe"],5),fmt(100*q["retention"],2) if q["retention"] is not None else "—",
                 fmt(q["full_db"]),fmt(q["crop_db"]),f"{g['pre_in_time']}/{g['assigned']}"]+[fmt(st[k]["p95"]) for k in ("final_to_linear","linear_to_raw","raw_to_output","output_to_decision","decision_to_publish","publish_to_actor")])
table(lines,["Сборка","Поддержаны пути","Точки","EPE, px192","Удержание, %","PSNR, дБ","Crop8, дБ","PRE вовремя","Последняя поза → линейный RGB",
             "Линейный RGB → шумный RAW","RAW → выход POST","POST → решение","Решение → публикация","Публикация → привод"],rows)
rows=[]
for n,branch in d["assignments"]:
    state=next(item for item in d["clips"] if item["clip_id"]==n)
    for a,label in names.items():
        item=r["routes"][n]["arms"][a+"/stop"];br=item["stop"]
        rows.append([n.rsplit("-",1)[1],fmt(state["speed"],2),label,item["first_red"] if item["first_red"] is not None else "—",
             br["frame"] if br else "—",br["tick"] if br else "—",fmt(br["age_event_ms"],2) if br else "—",fmt(item["extra_cm"],2),
             fmt(item["omit_extra_cm"],2),item["last_safe"],str(item["timely"]),fmt(item["fps"],2)])
table(lines,["Путь","м/с","Сборка","Первый кадр с красными фотонами","Первый STOP-кадр","Такт привода","Событие → тормоз, мс","Доп. выкат, см",
             "При пропуске, см","Последний допустимый такт","Вовремя","FPS"],rows)
lines+=["","### Как интерпретировать RAW","",
        "RAW сохраняет shot/read noise и полное изображение, детектор и все расходы на фактическую доставку. На этапе POST родной метод возвращает ссылку на исходный шумный RGB. "
        "В Photon ветви тот же вызов запускает фильтр и коррекцию по картам. В данном контролируемом сравнении обе ветви рассчитывают одинаковые карты. "
        "При RAW существующий ранний возврат оставляет такие карты в объекте камеры до конца прохода, а Photon потребляет подготовленные карты. Пиковая память процесса отдельно не измерялась.",
        "",f"Архив содержит {counts['streams']} полноценных видеопроходов, {counts['frames']} назначений, {counts['acks']} доставленных RGB, {counts['actor']} фактических 12D записей. "
        f"Воспроизведены {counts['samples']} физических оптических подвыборок, {counts['linear']} линейных массивов float64, {counts['raw']} шумных RAW и {counts['post']} выходов цифровой стадии. "
        f"Число точных моторных и телесных двойников по {counts['calibrators']} калибровкам равно {counts['twins']}/{counts['streams']}. "
        f"Проверены {counts['prefix_pairs']} пар общих префиксов до расхождения сцены или привода. Технических резервных назначений выдержки — {counts['fallback']}, тайлов запасного генератора шума — {counts['shot_fallback']}.",
        "", "[Регистрация](REGISTRATION.md) · [Данные по сборкам и маршрутам](results.json) · [Покадровые данные](scores) · "
        "[Условный физический предел](../north-star-acquisition-confirm-audit-v1/CLOCK_FLOOR.md) · [Полный независимый повтор](reproduce.sh)"]
assert {s["speed"] for s in d["clips"]}=={.34} and {b for _,b in d["assignments"]}=={"left"}
(root/"README.md").write_text("\n".join(lines)+"\n")
