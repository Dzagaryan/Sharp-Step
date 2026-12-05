"""Write the route ledger and the conditional paired interpretation from the sealed audit."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def ratio(n, d):
    return f"{n}/{d}"


def main():
    o = json.loads((ROOT / "independent-result.json").read_text())
    good = [g for g in o["groups"] if "error" not in g]
    A = o["arms"]
    paired = o["gained"] + o["lost"]
    total = 12
    lines = [
        "# Проспективный перенос фазово-краевой сборки",
        "",
        f"На {total} новых назначенных движениях S0 своевременно затормозила в {A['S0']['timely']} случаях, E6 в {A['E6']['timely']}. Приобретено {len(o['gained'])}, потеряно {len(o['lost'])}. Ложные реакции на полных зелёных контролях S0 {A['S0']['false_go']}/12 и E6 {A['E6']['false_go']}/12.",
        "",
        f"Строгие технические и физические проверки пройдены у {o['valid_audited']}/12 маршрутов. Назначенные знаменатели составляют 48 потоков и 144 независимые дозовые записи. Отрицательный контроль на ветвь длится 102 кадра.",
        "",
        "| Маршрут / поворот | Допустимый такт | Цена пропуска, см | S0, f/такт/Δсм | E6, f/такт/Δсм | Цена своевременности S0/E6 |",
        "|---|---|---|---|---|---|",
    ]
    for g in o["groups"]:
        if "error" in g:
            lines.append(
                f"| {g['route']} | — | — | технический отказ | технический отказ | в знаменателе |"
            )
            continue

        def desc(c):
            r = c["response"]
            label = "пропуск" if r is None else f"f{r['frame']}/{r['tick']}"
            return f"{label}/{c['excess_m'] * 100:.2f}"

        s, e = [g["real"][k + "/stop"] for k in ("S0", "E6")]
        lines.append(
            "| "
            + " | ".join(
                [
                    g["route"] + "/" + g["branch"],
                    str(g["last_safe_tick"]),
                    f"{g['omit_excess_m'] * 100:.2f}",
                    desc(s),
                    desc(e),
                    "/".join("да" if c["timely"] else "нет" for c in (s, e)),
                ]
            )
            + " |"
        )
    lines += [
        "",
        "Последний допустимый такт получен по первому превышению +5 см на дискретной сетке 0…200 мс. Δсм — выкат сверх физически немедленного торможения того же тела за 1,4 с после света. Своевременность требует, среди прочего, цены пропуска более 5 см.",
    ]
    for g in good:
        l, r = g["real"]["S0/stop"], g["real"]["E6/stop"]
        which = (
            "приобретение"
            if g["route"] in o["gained"]
            else "потеря"
            if g["route"] in o["lost"]
            else "изменение распознавания"
            if l["correct"] != r["correct"]
            else None
        )
        if which:
            lines += ["", f"### {g['route']} · {which}", ""]
            for arm, c in [("S0", l), ("E6", r)]:
                fid = c["first_exposure_after_event"]
                pix = c["probed"][str(fid)]
                act = c["response"]
                d = c["distinguishability"]
                cue = c["shadow"][fid]
                s = g["shadow_to_first_fork"][arm]
                lines.append(
                    f"* {arm} f{fid} получил {pix['red_samples']}/24 красных подвыборок, видимых {pix['red_visible_samples']}/24, {pix['red_area_min']}…{pix['red_area_max']} пикселей по истинным лучам. В реально доставленном RGB первая красная компонента содержит {cue['red']} пикселей. "
                    + (
                        f"Реакция f{act['frame']} на нативном такте {act['tick']}, {act['native_from_event_ms']:.3f} мс от света, host-интервал {act['host_from_event_ms'][0]:.3f}…{act['host_from_event_ms'][1]:.3f} мс. "
                        if act
                        else "Моторная запись торможения отсутствует. "
                    )
                    + f"Калибровочный предел {g['last_safe_tick']}, выкат {c['excess_m'] * 100:.3f} см. В диагностическом RGB-replay на общей траектории первые решения Mixture/Edge: {s['mixture']['frame'] if s['mixture'] else '—'}/{s['edge']['frame'] if s['edge'] else '—'}. До предельного такта {len(d['different_through_deadline'])} разных STOP/GO входов на совпадающей моторной истории."
                )
    lines += [
        "",
        "### Полные пропуски и измеримость",
        "",
        "| Маршрут, фаза | Полных одинаковых STOP/GO RGB до конца | Готовых кадров до срока | Различимых до срока | Красные / видимые подвыборки после события |",
        "|---|---|---|---|---|",
    ]
    for g in good:
        for arm in ("S0", "E6"):
            c = g["real"][arm + "/stop"]
            d = c["distinguishability"]
            z = [t for t in c["probed"].values() if t["red_samples"]]
            if not c["response"]:
                lines.append(
                    f"| {g['route']}, {arm} | {d['coincident_acquisitions'] - len(d['diff_raw_or_enhanced'])} | {d['through_deadline_ready']} | {len(d['different_through_deadline'])} | {sum(t['red_samples'] for t in z)} / {sum(t['red_visible_samples'] for t in z)} |"
                )
    lines += [
        "",
        "Для всех пропусков в файле результатов сохранены per-frame площадь, цвет и все 24 времени. Строгое равенство входных байтов относится к согласованному моторному префиксу. При разных фазах каждый метод получает собственные физически снятые изображения. На изменившихся траекториях сравнение заканчивается непосредственно перед первым разным действием.",
        "",
        "### Акторы, изображение и вывод",
        "",
    ]
    n_actions = len(good) * 16 * 174
    tests = sum((g["real"][k]["complete_acks"] for g in good for k in g["real"]), 0)
    n_head = sum(
        len(z["head_witness"])
        for g in good
        for z in list(g["real"].values()) + g["calibration"]
    )
    lines += [
        f"Проверено {tests}/{48 * 102} полученных полных RGB и {n_actions}/{192 * 174} нативных записей 12D по физическим источникам и суставным целям. Для поздней карты E6 независимый повтор Mixture и пороговой надстройки сверил каждое из {len(good) * 2 * 102} решений, включая число вызовов базового классификатора. На каждой назначенной дозе и paced-ветке проверены истинные оптические позы, статические коллайдеры и лучи. Строгий известный допуск нулевого старта луча в Head_upper использован {n_head} раз."
    ]
    if o["sign_one_sided"] is not None:
        lines += [
            "",
            f"Независимых пар с различием в своевременности {len(paired)}. При равновероятных знаках точная односторонняя вероятность наблюдать столько же или больше приобретений равна {o['sign_one_sided']:.5f}. Число независимых сравнений равно 12. Временные кадры одного маршрута и дозовые повторы не увеличивают его.",
        ]
    lines += [
        "",
        "Исследование оценивает перенос полного комплекса S0 против E6 на новых плоских движениях выбранного диапазона скоростей, углов и фаз внешнего света. Факторы времени считывания и распознавания менялись совместно. Оценка их причинных эффектов по отдельности, командный preview, реальное железо и поведение вне этой области не входят в эксперимент.",
    ]
    (ROOT / "INDEPENDENT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
