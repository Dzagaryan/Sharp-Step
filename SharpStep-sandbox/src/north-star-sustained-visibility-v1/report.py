"""Summarize open-ended optical visibility and the frozen tracking denominator."""
from collections import Counter
import os
from pathlib import Path
from diagnose import ROOT,SRC,N,read,save
import numpy as np


def pct(n,d):
    return f"{100*n/d:.2f}".replace(".",",")


def num(x):
    return "∞" if x is None else f"{x:.3f}".replace(".",",")


def main():
    totals=read(ROOT/"summary.json");geo=read(ROOT/"optical-geometry.json")["arms"];checked=read(ROOT/"independent-primary-audit.json")
    pilot={}
    for arm in totals:
        old=ROOT.parent/"north-star-sustained-live-v1/cases"
        sets=[np.load(path/"vision/frames.npz") for path in sorted(old.glob(f"*-{arm}"))]
        on=sum(np.isfinite(z["box_center_x"]).sum() for z in sets);alln=sum(len(z["box_center_x"]) for z in sets)
        for z in sets:z.close()
        pilot[arm]=dict(visible=int(on),assigned=alln)
    extended={}
    for arm,a in totals.items():
        rs=[read(p) for p in sorted((ROOT/"cases").glob(f"*-{arm}.json"))]
        frames=[v for x in rs for v in x["frames"]]
        visible=[v for v in frames if v["truth_u"] is not None]
        good=[v for v in visible if v["used"]]
        count4=sum(abs(v["truth_u"]-v["detected_u"])<=4 for v in good)
        count8=sum(abs(v["truth_u"]-v["detected_u"])<=8 for v in good)
        extended[arm]=dict(used_with_target_and_detector_within_4px=count4,
            used_with_target_and_detector_within_8px=count8,
            full_visibility_routes=sum(len(r["frames"])==N and all(v["truth_u"] is not None for v in r["frames"]) for r in rs),
            all_missing_center_or_action=a["assigned"]-len(good))
    save(ROOT/"mask-and-coordinate-audit.json",dict(pilot=pilot,discovery=extended))
    msg=["# Что ограничивает наведение по улучшенному видео", "",
        "На 25 парах основным ограничением оказалось отсутствие изображения цели в центре экспозиции. В записях двух вариантов набралось 44 100 доставленных изображений. Лишь один кадр с обнаруженной видимой целью был вытеснен при выборе более свежего. Когда камера проходила через виртуальную коробку, внешний вид цели исчезал для рендера. Ближние признаки для оценки качества видео и сама оранжевая цель наведения — разные объекты измерения.",
        "", "| За все назначения | Команды + датчики C | Датчики S |","|---|---:|---:|"]
    C,S=totals.values()
    def line(name,readout):
        msg.append(f"| {name} | {readout(C)} | {readout(S)} |")
    line("Запланировано центров", lambda a:a["assigned"])
    line("Улучшенный RGB реально доставлен",lambda a:a["recorded"])
    line("Нет записи эпизода",lambda a:a["missing"])
    line("Видна цель в центре → кадр применён",lambda a:a["by_visibility"]["visible"]["used"])
    line("Видна цель → кадр не применён",lambda a:a["by_visibility"]["visible"]["unused"])
    line("Цель не видна → кадр применён",lambda a:a["by_visibility"]["invisible"]["used"])
    line("Цель не видна → кадр не применён",lambda a:a["by_visibility"]["invisible"]["unused"])
    line("Из видимых применено к 33,333 мс",lambda a:f"{a['by_visibility']['visible']['used_within_period']}/{a['by_visibility']['visible']['n']}")
    line("Все назначенные с привязкой к мотору к 33,333 мс",lambda a:f"{a['within_33ms']}/{a['assigned']}")
    line("p95 центр → применение, все назначения, мс",lambda a:num(a["all_assignment_actuator_age_ms"]["p95"]))
    line("p95 условно среди применённых кадров, мс",lambda a:num(a["actual_finite_used_age_ms"]["p95"]))
    line("p95 на GT-видимых, включая неприменённые, мс",lambda a:num(a["by_visibility"]["visible"]["nominal_age_all"]["p95"]))
    line("p95 центр → улучшенный RGB, записанные кадры, мс",lambda a:num(a["known_enhancement_ready_ms"]["p95"]))
    msg += ["", f"В прежнем трёхмаршрутном пилоте были видимы {pilot['motion_c-photon_c']['visible']}/{pilot['motion_c-photon_c']['assigned']} центров C и {pilot['motion_s-photon_s']['visible']}/{pilot['motion_s-photon_s']['assigned']} S. В новых назначениях C цель видна в {pct(C['by_visibility']['visible']['n'],22500)}% случаев, у S установлена видимость в {pct(S['by_visibility']['visible']['n'],22500)}% всех назначений. В неотснятом S-эпизоде неизвестна видимость ещё 900 центров. Ни один его кадр не засчитан как положительный исход.",
           "", f"Состояние контроллера target_lost зафиксировано {C['status_counts']['target_lost']} раз для C и {S['status_counts']['target_lost']} для S. При потере цели контроллер использует базовое значение yaw по расписанию. Моторная политика продолжает работу. У такого кадра отсутствует подтверждённая привязка собственного зрительного наведения к действию. Superseded зафиксирован {C['status_counts'].get('superseded',0)} и {S['status_counts'].get('superseded',0)} раз соответственно. Для всех {C['used']+S['used']} подтверждённых применений восстановлены SHA 12-мерных моторных векторов.",
           "", "## Почему пропадает цель", "", "| Проверка в центре кадра | C | S |","|---|---:|---:|"]
    for k,label in (("all_target_corners_outside_one_frustum_plane","Вся коробка вне одной плоскости поля зрения"),
                    ("no_pixel_intersects_target_in_isolated_view","При отдельном рендере без заслонения ни один пиксель не пересекает коробку"),
                    ("optical_center_inside_target","Оптический центр камеры внутри целевой коробки"),
                    ("occluded_in_scene","Цель видна при удалении других объектов"),
                    ("camera_outside_optical_room","Оптический центр покинул границы комнаты")):
        av=[v["invisible_partition"].get(k,0) for v in geo.values()]
        msg.append(f"| {label} | {av[0]} | {av[1]} |")
    msg+=["", "Присутствие определяется физической маской целевого объекта в резком центре экспозиции. В отдельной проверке кадры с обнаружением при пустой центральной маске повторно отрендерены по фактической глобальной выдержке: у C настоящая цель отсутствует во всех 24 подкадрах во всех 362 таких детекциях, у S в 324 из 325. В одном S-кадре часть цели появилась внутри выдержки. Целевой объект является частью оптического мира, подтверждение столкновения тела с материальной коробкой потребовало бы контактной модели этой коробки.",
          "", "## Что меняет обработка пикселей", "",
          "На каждом записанном маршруте обе версии одного и того же изображения переданы одному штатному цветовому детектору. Использованы 30 ранее назначенных неперекрывающихся окон по 12 кадров, SHA обоих изображений и точное совпадение повторной детекции улучшенного изображения с живым журналом проверены покадрово.",
          "", "| Парная проверка | C | S |","|---|---:|---:|"]
    line("Запланировано пар исходный/улучшенный",lambda a:a["paired_window"]["assigned"])
    line("Есть обе версии изображения",lambda a:a["paired_window"]["paired_pixels"])
    line("Оптически видимые центры",lambda a:a["paired_window"]["visible"])
    line("Обнаружены среди видимых, исходный → улучшенный",lambda a:f"{a['paired_window']['raw']['detected_visible']} → {a['paired_window']['output']['detected_visible']}")
    line("Обнаружены при отсутствующей центральной маске",lambda a:f"{a['paired_window']['raw']['detected_without_gt']} → {a['paired_window']['output']['detected_without_gt']}")
    line("Средняя ошибка центра на общей поддержке, px",lambda a:f"{num(a['paired_window']['raw']['centroid_abs_error_common_support']['mean'])} → {num(a['paired_window']['output']['centroid_abs_error_common_support']['mean'])}")
    line("p95 ошибки центра на общей поддержке, px",lambda a:f"{num(a['paired_window']['raw']['centroid_abs_error_common_support']['p95'])} → {num(a['paired_window']['output']['centroid_abs_error_common_support']['p95'])}")
    msg+=["", "На видимых центрах не было ни одного случая, где смена обработки меняла сам факт обнаружения. Фильтрация уменьшала число ложных срабатываний на центральных масках без цели и слегка увеличивала среднюю ошибку координаты на общей поддержке. Это относится к штатному цветовому детектору и данным окнам. Невидимость задаётся геометрией фактической камеры, целью и траекторией; разложить их на отдельные причинные доли без дополнительного вмешательства нельзя.",
          "", f"Проверка основного результата сохранила {checked['valid_pairs']}/25 маршрутных пар с валидной геометрией и поддержкой. Допустимый интервал среднего EPE(S)−EPE(C) по всем назначениям [{num(checked['epe_gain_range_px'][0])}, {num(checked['epe_gain_range_px'][1])}] px. Одностороннее подтверждение по первичному протоколу недоступно. Этот диагностический разбор не меняет замороженных критериев и не исключает неудобные маршруты.",
          "", "Исходные знаменатели и условные часы представлены в [summary.json](summary.json), физическая классификация — в [optical-geometry.json](optical-geometry.json), аудит зарегистрированного вывода — в [independent-primary-audit.json](independent-primary-audit.json).",""]
    (ROOT/"README.md").write_text("\n".join(msg))


if __name__=="__main__":
    main()
