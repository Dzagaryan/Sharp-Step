import json
from pathlib import Path

R=Path(__file__).resolve().parent


def num(x,d=2):
    return "—" if x is None else f"{x:.{d}f}".replace(".",",")


def render():
    v=json.loads((R/"results.json").read_text());p=v["primary"];h=v["host"];groups=v["restoration_groups"]
    arms=("P0","M0");baseline,candidate=(groups[a] for a in arms)
    ix={(r["route"],r["color"],r["arm"]):r for r in v["native_records"]}
    gain="выполнен" if v["confirmatory_gate"] else "не выполнен"
    ci=lambda s:"["+"; ".join(num(a) for a in s["interval95"])+"]"
    lines=["# Реакция на неожиданный цвет при всех физических фазах камеры",
           "",
           f"На 20 новых стартовых состояниях смешанный декодировщик M изменил среднее время первого правильного действия на {num(p['mean'])} мс в сторону более раннего ответа. Парный 95% интервал выигрыша по физическим моторным часам равен {ci(p)} мс. Зарегистрированный критерий подтверждения {gain}. M был раньше в {p['earlier']}/20 фаз, пришёл на тот же моторный такт в {p['unchanged']}/20, позже — в {p['later']}/20. На часах компьютера средний выигрыш составил {num(h['mean'])} мс {ci(h)}.",
           "",
           f"Оба метода прошли все 20 заранее назначенных фаз по одному разу. У P правильное физическое действие в пределах 300 мс было в {baseline['correct_actions_by_300ms']}/20 случаев, у M — в {candidate['correct_actions_by_300ms']}/20. Повтор прежнего оранжевого материала дал {baseline['false_shams']}/20 ложных реакций P и {candidate['false_shams']}/20 M. Односторонняя верхняя 95% биномиальная граница доли ложных событий M — {num(100*candidate['upper95_false_sham_rate'],2)}%. Она использует модель независимых стартов с общим риском. При одном наблюдении в каждой фазе отдельный риск для данной фазы оценить нельзя.",
           "",
           "| Старт | Фаза смены, мс из 100 | Назначенный цвет | Частичный кадр (новых из 24) | Задержка P / M, мс от события | Выигрыш M, мс | Источник P / M | Общая физическая история до первого действия |",
           "|---|---:|---|---|---|---:|---|---|"]
    for q in v["pairs"]:
        a,b=(ix[q["route"],q["color"],arm] for arm in arms)
        partial="—" if q["mixed_frame"] is None else f"f{q['mixed_frame']} ({q['mixed_subsamples']}/24)"
        latency=" / ".join(num(x,0) for x in q["primary_capped_ms"])
        source=" / ".join("—" if x["source_frame"] is None else f"f{x['source_frame']}" for x in (a,b))
        lines.append(f"| {q['route'][-2:]} | {q['phase_ms']} | {q['color']} | {partial} | {latency} | {num(q['primary_gain_ms'],0)} | {source} | {'да' if q['same_physics_until_earliest_event'] else 'нет'} |")
    lines+=["",
           "Время в таблице относится к первому правильному двухтактовому повороту ±0,30 рад/с, проверенному по реальному моторному запросу, 12D актору и суставным целям. Горизонт 300 мс применяется ко всем назначениям. Если знака нет, он преждевременен или ошибочен, в первичном расчёте сохраняется значение 300 мс. Отрицательный выигрыш означает более позднее действие M.",
           "",
           "| Отдельная диагностика | Число фаз | Средний выигрыш M, мс | Раньше / одновременно / позже |",
           "|---|---:|---:|---:|"]
    for k,title in (("mixed","Физически смешанный кадр"),("no_mixture","Между экспозициями"),("red","Красный"),("green","Зелёный")):
        d=v["subgroups"][k]
        lines.append(f"| {title} | {d['n']} | {num(d['mean'])} | {d.get('earlier',0)} / {d.get('unchanged',0)} / {d.get('later',0)} |")
    # Общая физическая предыстория и независимая замена декодера на тех же пикселях.
    positives=[q for q in v["pairs"] if q["primary_gain_ms"]>1e-7]
    strict=sum(q["same_physics_until_earliest_event"] for q in positives)
    cross=0
    for q in positives:
        both=[ix[q["route"],q["color"],a]["first_signs_on_identical_received_rgb"] for a in arms]
        if all(z["M0"] and z["P0"] and z["M0"]["sign"]==z["P0"]["sign"]==q["color"] and
               z["M0"]["tick"]<z["P0"]["tick"] for z in both):cross+=1
    lines+=["",
            f"В {strict} из {len(positives)} пар с ранним действием M совпала физическая предыстория вплоть до первого события. В {cross} из {len(positives)} пар оба детектора дополнительно прочитали один и тот же реально полученный поток по очереди, и M извлёк правильный знак раньше на обеих физических записях. Подэкспозиции посчитаны независимо от детектора и от факта доставки.",
            "",
            "| Сборка | Пригодных маршрутов | Все подтверждения / назначения | Возраст p95 основных / всех / хвоста, мс | Основные до 33,33 мс | Среднее маршрутных p95 декодирования, мс | Диапазон FPS |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        g=groups[arm]
        ages=" / ".join(num(g[k]) for k in ("primary_age_p95_ms","all_age_p95_ms","tail_age_p95_ms"))
        fps="…".join(num(n,3) for n in g["fps_range"])
        lines.append(f"| {arm} | {g['technical_qualified']}/40 | {g['received']}/{g['all_frames']} | {ages} | {g['one_period_primary']}/{g['primary_frames']} | {num(g['mean_route_decode_p95_ms'],3)} | {fps} |")
    common=[q for q in v["pairs"]+v["neutral"] if q["same_inputs_exact_paired_optical_prefix_frames"]]
    count=sum(q["same_inputs_exact_paired_optical_prefix_frames"] for q in common)
    full=max(abs(q["prefix_full_gain_db"]) for q in common);crop=max(abs(q["prefix_crop_gain_db"]) for q in common)
    lines+=["",
            f"На {count} общих кадрах до фактического расхождения физики сверена интегрированная яркость. Для всех таких пар наибольшая абсолютная разность средних full/crop8 PSNR равна {num(full,6)}/{num(crop,6)} дБ. После расхождения для каждой ветви в results.json хранится PSNR по собственной походке. Возраст задан от зарегистрированных физических часов центра до подтверждения привода; пропуску соответствует +∞. Все 72 запланированных кадра учтены, у основных 60 и хвостовых 12 есть отдельные знаменатели.",
            "",
            f"Фактическое стандартное отклонение 20 парных разностей — {num(p['sd'])} мс. До запуска условная мощность 80% при двустороннем уровне 0,05 достигалась для сдвига {num(v['planned_precision'][0]['mde80_ms'])} мс при SD 10 мс и {num(v['planned_precision'][1]['mde80_ms'])} мс при SD 20 мс. Для каждой фазы измерялось только одно новое состояние. Вывод относится к равномерному распределению 5-мс фаз этих маршрутов, оптике GS8, текущему изображению и этому двоичному материалу. Более широкие условия освещения/материалов и индивидуальные сроки прочих видеокадров требуют самостоятельной выборки.",
            "",
            "[Доэкспериментальная регистрация](REGISTRATION.md) · [Полная таблица, физика и часы](results.json) · [Оптическая сверка](../north-star-mixed-material-phase-confirm-optics-v1/README.md) · [Четыре предварительных состояния](../north-star-mixed-material-native-dev-v1/README.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    print(render(),end="")
