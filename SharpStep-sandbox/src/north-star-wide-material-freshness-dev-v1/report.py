"""Таблицы парных задержек физического события и полного покрытия."""
import json
from collections import Counter
from pathlib import Path

HERE=Path(__file__).resolve().parent


def read(p):
    return json.loads((HERE/p).read_text())


def result():
    full=read("results.json")
    cases=full["runs"];counts=Counter(row["classification"] for row in cases)
    total_ticks=sum(len(r["active_ticks"]) for r in cases)
    neutral=read("calibration.json")["old_neutral"]
    negatives={k:sum(v["counts"][k].get("unknown",0) for v in neutral.values()) for k in ("raw","enhanced")}
    assert negatives=={"raw":864,"enhanced":864}
    rows={(r["route"],r["color"],r["arm"]):r for r in cases}
    lines=["# Когда фактически использован новый цвет",
           "",
           f"В {len(cases)} назначениях двух стартовых состояний первое срабатывание имело правильный знак и содержало отсчёты нового физического материала в {counts['correct']} случаях. Преждевременных срабатываний — {counts['premature']}, неверных направлений — {counts['wrong_direction']}, пропущенных событий — {counts['no_event']}. Всего проверено {total_ticks} моторных тактов с заменой yaw на ±0,30 рад/с. По архивам сверены входные RGB, фактический запрос скорости корпуса, суставные цели и 12D выхода актора. Начало события получено из фактического присваивания и считывания USD-свойства.",
           "",
           "Таблица показывает номер изображения, давшего первый зафиксированный знак на приводе, время от события до этого моторного такта в симуляции и измеренное время от записи материала до применения на монотонных часах компьютера. Для каждого регулятора сравниваются стандартная фаза и опережение 7,5 мс. Положительная разница означает, что ранняя камера донесла новый сигнал позднее.",
           "",
           "| Старт | Материал | Регулятор | Кадр 0 / −7,5 мс | Реакция 0 / −7,5 мс, время симуляции, мс | Разница, мс | Реакция 0 / −7,5 мс, часы CPU, мс |",
           "|---|---|---|---|---|---:|---|"]
    effects=Counter()
    for start in sorted({r["route"] for r in cases}):
        for color in ("red","green"):
            for family in ("S","C","L"):
                fixed,early = [rows[start,color,family+f] for f in ("0","7")]
                if fixed["classification"]!="correct" or early["classification"]!="correct":
                    lines.append(f"| {start} | {color} | {family} | — | {fixed['classification']} / {early['classification']} | — | — |")
                    effects["unidentified"]+=1
                    continue
                a,b=fixed["source"],early["source"]
                diff=b["issue_rel_native_ms"]-a["issue_rel_native_ms"]
                effects["later" if diff>.01 else "earlier" if diff<-.01 else "same"]+=1
                lines.append(f"| {start[-2:]} | {color} | {family} | {a['frame']} / {b['frame']} | {a['issue_rel_native_ms']:.0f} / {b['issue_rel_native_ms']:.0f} | {diff:+.0f} | {a['applied_rel_host_ms']:.2f} / {b['applied_rel_host_ms']:.2f} |")
    merged=len(full["red_green_pairs"])
    matched=sum(x["pair_physically_matched_until_first_event_and_body_forked_there"] is True for x in full["red_green_pairs"])
    actor_300=sum(x["max_red_green_difference_within_300ms_l2"]["raw_actor"]>0 for x in full["red_green_pairs"])
    source_raw=sum(row["source"] is not None and
                   (row["first_raw_event"] is None or row["first_raw_event"]>row["source"]["frame"]) for row in cases)
    nominal=Counter()
    for r in cases:
        x=next(u for u in r["target_adjacent"] if u["frame"]==r["expected_target_frame"])
        nominal[(r["route"],r["arm"],x["new_material_subsamples"],x["exposure_ms"])]+=1
    lines += ["",
              f"По моторным тактам ранняя камера ответила позднее в {effects['later']} из 12 пар, одновременно в {effects['same']} и раньше в {effects['earlier']}. В {source_raw} из {len(cases)} случаев архивный сырой RGB к моменту распознанного по Photon кадра ещё не дал ни одного знака. Сравнение RAW и Photon здесь описывает те же записанные изображения. Привод этой серии получал Photon.",
              "",
              f"Из {merged} сопряжённых проездов с противоположными материалами в {matched} сохранилась одинаковая наблюдаемая физическая предыстория до первого события, а ожидаемый запрос корпуса разошёлся именно на этом такте. В {actor_300} парах 12D выходы актора действительно различались в течение 300 мс после переключения материала. При раннем физическом расхождении разницу пары нельзя полностью отнести к цвету. Координаты первого расхождения, номера кадров и нормы фактических выходов приводятся для каждой пары в results.json.",
              "",
              "| Старт | Сборка | Подэкспозиции нового материала в исходном назначенном кадре (из 24) | Выдержка, мс | Число материалов |",
              "|---|---|---:|---:|---:|"]
    for (rid,arm,count,ms),n in sorted(nominal.items()):
        lines.append(f"| {rid[-2:]} | {arm} | {count} | {ms} | {n} |")
    lines += ["",
              "Число подэкспозиций показывает временную поддержку реально изменившегося материала. Видимость и пригодность для распознавания проверяются отдельно по готовому RGB. На старых нейтральных архивах детектор не подал цветового знака ни на одном из 864 RAW и 864 Photon. Контроллер получает только текущую доставленную копию RGB и базовую команду. Номер, знак и два реально применённых такта восстановлены независимо от журналируемого решения.",
              "",
              "Область вывода — короткая направленная коррекция при внешнем переключении материала движущегося кубоида. В каждом из двух открытых стартовых состояний проверены оба цвета на одной конфигурации симулированной камеры. Требование о сроке ≥95% всех кадров требует отдельных интервенций.",
              "",
              "[Замороженный протокол](REGISTRATION.md) · [Все события, применённые команды и физические пары](results.json) · [Лабораторный контроль](calibration.json) · [Дизайн основного эксперимента](../north-star-wide-adc-phase-live-dev-v1/REGISTRATION.md)"]
    return "\n".join(lines)+"\n"


if __name__=="__main__":
    print(result(),end="")
