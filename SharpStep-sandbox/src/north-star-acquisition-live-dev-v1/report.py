"""Generate the human-readable study report from the independently verified stream records."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
v = json.loads((ROOT/"results.json").read_text())
gs, counts = v["groups"], v["counts"]
selected = v["selected"]
f = lambda x,d=3:"—" if x is None else f"{x:.{d}f}".replace(".",",")
def pair(x): return f"{f(x['p50'])} / {f(x['p95'])}"
def role(arm): return ("с планом" if arm[0]=="P" else "измерения") + (" · ускоренная" if arm.endswith("x") else " · штатная")
def gain(arm, kind, group, key):
    return gs[arm][kind][group][key]["p95"] - gs[arm+"x"][kind][group][key]["p95"]
enabled=" и ".join(name for name, flag in (("накопление яркости по полосам",selected["radiance"]),("фотонное преобразование с подготовленной последовательностью PCG64",selected["shot"])) if flag)
text=[
    "# Полная камера Go2 при ускоренном получении изображения",
    "",
    f"На двух разработочных поворотах выполнены {counts['cases']} нативных симуляций Go2. "
    f"Испытаны {enabled}. Для систем S и P сохранены один быстрый Photon, глобальный затвор, "
    "общая фаза −6 мс и исходный детектор. S использует доставленные измерения, P дополнительно знает выданный план "
    "поворота при подготовке выдержки. При физике 200 Гц камера даёт 384×216, 30 кадров/с, привод записывается на 50 Гц. "
    "Тест относится к общей реализации виртуальной камеры на CPU.",
    "",
    f"При ускорении общей камеры p95 от исходного планового центра до записи в привод на STOP-маршрутах уменьшился у сенсорного метода "
    f"с **{f(gs['Sm6']['stop']['motor']['common']['p95'])} до {f(gs['Sm6x']['stop']['motor']['common']['p95'])} мс**, "
    f"у метода с ранним планом — с **{f(gs['Pm6']['stop']['motor']['common']['p95'])} до {f(gs['Pm6x']['stop']['motor']['common']['p95'])} мс**. "
    f"При одинаковой быстрой камере выигрыш плана относительно сенсорной базы равен **{f(gs['Sm6x']['stop']['motor']['common']['p95']-gs['Pm6x']['stop']['motor']['common']['p95'])} мс**. "
    "Во всех четырёх вариантах контроллер начал торможение на одинаковом моторном такте каждого маршрута.",
    "",
    "## От закрытия до фактического применения",
    "",
    "Первичный срез включает все 204 кадра двух проходов STOP каждой сборки. Время в ячейках — медиана / p95 в миллисекундах. "
    "Последний отсчёт — первый 200-Гц шаг с полностью доступными позами экспозиции. Оптическое закрытие независимо привязано "
    "к монотонным часам интерполяцией ближайших двух таких шагов.",
    "",
    "| Сборка | Последний отсчёт → публикация | Закрытие → публикация | Собственный центр → привод | Общий центр → привод | В 6 мс после последнего отсчёта | За период камеры от общего центра | Вовремя STOP | Ложные GO |",
    "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
for arm in ("Sm6","Sm6x","Pm6","Pm6x"):
    s,green=gs[arm]["stop"],gs[arm]["go"]
    stages = s["stages"]
    text.append(f"| {role(arm)} | {pair(stages['final_to_publish'])} | {pair(stages['close_to_publish'])} | "
                f"{pair(s['motor']['center'])} | {pair(s['motor']['common'])} | {s['within6']['final_to_publish']}/204 | "
                f"{s['in_period_common']}/204 | {s['timely']}/2 | {green['false_cases']}/2 |")
text += ["", "| Сравнение | Выигрыш выдачи после последнего отсчёта, STOP / GO, p95 мс | Выигрыш от общего центра до привода, STOP / GO, p95 мс | Одноимённый STOP-кадр на более раннем / том же / позднем такте |",
         "|---|---:|---:|---:|"]
for arm in ("Sm6","Pm6"):
    picks = [r for key,r in v["routes"].items() if key.endswith("/"+arm+"/stop")]
    slot = " / ".join(str(sum(len(r["slots"][k]) for r in picks)) for k in ("earlier","same","later"))
    pub = " / ".join(f(gain(arm,k,"stages","final_to_publish")) for k in ("stop","go"))
    motor = " / ".join(f(gain(arm,k,"motor","common")) for k in ("stop","go"))
    text.append(f"| {arm}, штатная минус ускоренная | {pub} | {motor} | {slot} |")
text += ["", "Вклад раннего командного пакета оценён на одинаковой реализации камеры. "
         "EPE усредняется только по маршрутам с измеримыми ближними треками, PSNR — по обоим.",
         "", "| Реализация | S минус P, p95 центр → привод, мс | Выигрыш P по EPE, px192 | Изменение удержания, п.п. | Изменение полного PSNR, дБ | Поддержанные маршруты S / P |",
         "|---|---:|---:|---:|---:|---:|"]
for suffix,label in (("", "Штатная"), ("x", "Ускоренная")):
    s,p = (gs[tag+suffix]["stop"] for tag in ("Sm6","Pm6"))
    a,b = s["quality"]["available"],p["quality"]["available"]
    epe = None if a["epe"] is None or b["epe"] is None else a["epe"]-b["epe"]
    retention = None if a["retention"] is None or b["retention"] is None else (b["retention"]-a["retention"])*100
    text.append(f"| {label} | {f(s['motor']['common']['p95']-p['motor']['common']['p95'])} | {f(epe,5)} | {f(retention,2)} | "
                f"{f(b['full_db']-a['full_db'])} | {s['supported']}/2 · {p['supported']}/2 |")
text += ["","## Где изменилось время",
         "",
         "| Сборка, STOP | Последний отсчёт → линейное RGB | Линейное → шумное RGB | Шумное → улучшенное | Улучшенное → решение | Решение → публикация | Подготовка шума до кадра | Ожидание подготовки |",
         "|---|---:|---:|---:|---:|---:|---:|---:|"]
for arm in ("Sm6","Sm6x","Pm6","Pm6x"):
    s=gs[arm]["stop"]["stages"]
    cells = [pair(s[k]) for k in ("final_to_linear","linear_to_raw","raw_to_enhanced","enhanced_to_decision","decision_to_publish","read_noise_prepare_ms","read_noise_wait_ms")]
    text.append("| "+role(arm)+" | "+" | ".join(cells)+" |")
bounds=json.loads((ROOT/"stage-bound.json").read_text())
text+=["","В условной проверке для каждого кадра вычитаем цену одной стадии из наблюдавшегося времени до публикации и сохраняем остальные затраты. "
       "Слева в ячейке остаточный p95 в мс, справа число кадров в 6 мс из 204. Это диагностические пределы при прежней нагрузке.",
       "","| Ускоренная система, STOP | Исходный замер | Мгновенное накопление | Мгновенный шум | Мгновенное восстановление | Мгновенное решение и выдача | Мгновенные накопление и шум |",
       "|---|---:|---:|---:|---:|---:|---:|"]
for arm in ("Sm6x","Pm6x"):
    z=bounds[arm]["stop"]
    cells=[f"{f(x['p95_ms'])} / {x['within6']}" for x in z.values()]
    text.append("| "+role(arm)+" | "+" | ".join(cells)+" |")
text += ["","## Результат первого физического ответа и качество видео",
         "",
         "| Маршрут/источник | Кадр STOP штатной / ускоренной | Событие → мотор, мс | Лишний выкат, см | Ближних опор | EPE, px192 | Удержание, % | PSNR полного изображения / crop8, дБ (штатная → ускоренная) |",
         "|---|---:|---:|---:|---:|---:|---:|---|"]
for k,r in sorted(v["routes"].items()):
    if k.endswith("/go"):continue
    a,b=(r[t] for t in ("standard","accelerated"))
    qa,qb=[x["quality"]["scores"]["available"] for x in (a,b)]
    def both(func): return " / ".join(str(func(x)) for x in (a,b))
    def o(x,field):return x["brake"][field] if x["brake"] else None
    rgb = " → ".join(f"{f(q['full_db'])} / {f(q['crop_db'])}" for q in (qa,qb))
    ee = " / ".join(f(q["epe"],5) for q in (qa,qb))
    rr = " / ".join(f(100*q["retention"],2) if q["retention"] is not None else "—" for q in (qa,qb))
    text.append(f"| {k.removesuffix('/stop')} | {both(lambda x:o(x,'frame') if x['brake'] else 'пропуск')} | "
                f"{both(lambda x:f(o(x,'native_event_ms'),2))} | {both(lambda x:f(x['budget']['extra_cm'],2))} | "
                f"{both(lambda x:x['quality']['eligible'])} | {ee} | {rr} | {rgb} |")
text += ["",f"Для {counts['exact_linear']} полных кадров независимо пересчитан накопленный линейный RGB в float64 "
         f"по {counts['samples']} нативным подвыборкам своего пути. Все {counts['exact_raw']} шумные изображения, "
         f"{counts['exact_post']} результатов штатной постобработки и {counts['acks']} полученных приводом RGB "
         f"проверены побайтно. Фактических записей актора и его суставных целей — {counts['actors']}. "
         f"Физический двойник по принятому такту и полной траектории совпал в {counts['exact_physics_twins']} из {counts['cases']} "
         f"случаев по {counts['clock_doses']} ранее исполненным калибровкам. Работу реализации подтверждают {counts['strip_groups']} "
         f"реально поданных порций яркости и {counts['filter_calls']} вызовов одинакового фильтра. В штатную генерацию шума из-за "
         f"исчерпания пула было перенаправлено тайлов ускоренного кода — {counts['fallback_tiles']}.",
         "",
         "Сравнение проводится на двух ранее изученных движениях с одним исполнением на каждый цвет и вариант. "
         "Измеренные миллисекунды характеризуют работу виртуальной камеры на этом процессоре. Проверка пользы плана на независимых движениях требует предоставления "
         "обеим системам одинакового способа получения полного кадра.",
         "",
         "[Регистрация и критерии внедрения](REGISTRATION.md) · [Фактические компоненты](selected.json) · "
         "[Покадровые и маршрутные результаты](results.json) · [Воспроизведение скоринга](reproduce.sh)"]
(ROOT/"README.md").write_text("\n".join(text)+"\n")
