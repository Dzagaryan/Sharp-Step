import json
from pathlib import Path

R=Path(__file__).resolve().parent
def num(x,n=2):return "—" if x is None else f"{x:.{n}f}".replace(".",",")
def summarize():
    data=json.loads((R/"results.json").read_text())
    events=[(rid,v["branches"]["event"]) for rid,v in data.items() if v["branches"]["event"]]
    finite=[(r,d) for r,d in events if d["functional_deadline"]["type"]=="direct"]
    uniform=[v["branches"]["uniform"] for v in data.values()]
    left,right=(data[r]["branches"]["event"] for r in ("anticipate-01","anticipate-04"))
    ca,cb=left["conditions"],right["conditions"]
    later=cb["lag1"]["triggers"][0]
    pca,pcb=ca["positive"],cb["positive"]
    max_wait=max(z["max_released_packet_after_poll_ms"] for d in data.values() for b in d["branches"].values()
                 if b for z in b["conditions"].values())
    quality=[json.loads(p.read_text()) for p in (R/"scores").glob("*.json")]
    n_uniform=sum(x is not None and x.get("functional_deadline",{}).get("type")=="direct" for x in uniform)
    lines=["# Индивидуальный срок зрительного кадра, запустившего коррекцию RSfull",
           "",
           f"У {len(finite)} из {len(events)} зарегистрированных кадров, которые действительно запустили 15-тактовую превентивную коррекцию RSfull, найден прямой интервал для физически применённого кадра. Порог вреда — ухудшение модуля геометрической ошибки наведения относительно целевого направления более чем на 4 пикселя исходной камеры за 300 мс. На двух новых независимых маршрутах событие запуска в заданном диапазоне не встретилось. В отдельной выборке четырёх равновероятных кадров индивидуальный срок по этому правилу удалось установить в {n_uniform}/4. Выбранные по событию строки и случайные строки имеют разные знаменатели.",
           "",
           "| Маршрут | Кадр запуска | Штатный акт / +1 | Измеренный допустимый и недопустимый возраст от центра | Пик ухудшения при +1 / изъятии, исходные px | Видимых центров при +1 / изъятии |",
           "|---|---:|---:|---|---:|---:|"]
    for rid,d in events:
        a=d["conditions"];b=d["functional_deadline"]
        lim=(f"{num(b['lower_native_age_ms'])} ≤ D < {num(b['upper_native_age_ms'])} мс" if b["type"]=="direct" else b["type"])
        lines.append(f"| {rid} | {d['frame']} | {a['base']['applied_tick']} / {a['lag1']['applied_tick']} | {lim} | {num(a['lag1']['max_absolute_tracking_worsening_px'])} / {num(a['omit']['max_absolute_tracking_worsening_px'])} | {a['lag1']['n_joint_visible']}/10 / {a['omit']['n_joint_visible']}/10 |")
    lines+=["",
            f"В естественном исходном потоке host-возраст этих кадров составил {num(left['natural_host_age_ms'])} и {num(right['natural_host_age_ms'])} мс от интерполированной отметки центра. На +1 такт он достиг {num(ca['lag1']['observed_host_age_ms'])} и {num(cb['lag1']['observed_host_age_ms'])} мс. В первом случае риск вырос с {num(ca['base']['source_risk'],3)} до {num(ca['lag1']['source_risk'],3)} и тот же кадр всё ещё запустил коррекцию. Во втором риск того же RGB при более поздней доступной сенсорной истории упал с {num(cb['base']['source_risk'],3)} до {num(cb['lag1']['source_risk'],3)}, следующая коррекция возникла только на f{later['frame']}/k{later['tick']}. Само изображение не менялось до вмешательства.",
            "",
            "Условия индивидуального интервала включают правильную исходную координату, применение опоздавшей копии на собственном 12D-такте, совместную видимость во всех десяти точках, отдельный вред полного изъятия и монотонный переход через допуск среди прямо испытанных доз. Возраст внутри интервала не сканировался. Для вытесненной копии существует лишь запрошенный слот доставки. Удаление и более старое наблюдение могут вести к одному и тому же позднейшему управлению.",
            "",
            "| Назначение | Режим | Слот / реальный моторный такт | Возраст от центра, сим. / host мс | Пик изменения проекции / ухудшения точности, исходные px | Общая видимость | Фактически изменённые 12D-такты |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for rid,v in data.items():
        for pname in ("event","uniform"):
            z=v["branches"][pname]
            if not z or z.get("nominally_unreceived",False):continue
            for label in ("base","lag1","lag2","omit","positive"):
                if label not in z["conditions"]:continue
                b=z["conditions"][label];status="вытеснен" if b["superseded"] else "изъят" if b["withheld"] else str(b["applied_tick"])
                mode=dict(base="штатно",lag1="+1 такт",lag2="+2 такта",omit="изъятие",positive="контроль привода")[label]
                probe="E" if pname=="event" else "U"
                lines.append(f"| {rid}, {probe}/f{b['frame']} | {mode} | {b['due_tick'] if b['due_tick'] is not None else '—'} / {status} | {num(b['native_age_ms'])} / {num(b['observed_host_age_ms'])} | {num(b['peak_trajectory_delta_px'])} / {num(b['max_absolute_tracking_worsening_px'])} | {b['n_joint_visible']}/10 | {len(b['motors']['raw_actor']['changed_ticks'])} |")
    total=sum(a["full_flow"]["planned"] for a in data.values())
    lo=sum(a["full_flow"]["bound_direct_count"][0] for a in data.values())
    hi=sum(a["full_flow"]["bound_direct_count"][1] for a in data.values())
    u_omit_within=sum(x["conditions"]["omit"]["harm_label"]=="within" for x in uniform if x and not x.get("nominally_unreceived",False))
    lines+=["",
            "## Что доказано для потока",
            "",
            f"На 4×60 запланированных штатных кадрах строго подтверждённая доля, соединяющая корректную свежую координату со своим индивидуальным физическим сроком, имеет границы **{lo}/{total} … {hi}/{total}**. Нижняя граница учитывает только уникальные кадры с прямым испытанным сроком. Верхняя требует хотя бы правильной координаты в экспозиции и на реальном такте. Это границы четырёх записей, а вероятность в популяции зависит от частоты аналогичных событий на незнакомых маршрутах. У {u_omit_within}/4 равновероятных кадров даже полное изъятие укладывалось в функциональный допуск на всех десяти центрах.",
            "",
            "| Маршрут | Штатно принято / план | Правильная координата при съёмке и применении | Строгое доказательство вовремя |",
            "|---|---:|---:|---:|"]
    for rid,a in data.items():
        z=a["full_flow"]
        lines.append(f"| {rid} | {z['acknowledged']} / {z['planned']} | {z['fresh_source_and_use']} | {', '.join('f'+str(i) for i in z['confirmed_direct_frames']) or '—'} |")
    lines+=["",
            f"Для всех {len(quality)} исполненных ветвей проверены таймеры физики и камеры; штатные технические допуски прошли {sum(q['qualified'] for q in quality)}/{len(quality)}. По всем четырём маршрутам неизменённый клон побайтно воспроизвёл 497 физических шагов, 124 реальных выхода 12D и всю оптическую запись из 72 RAW/Photon. Для интервенций проверены собственная физика и суставные команды до причинной развилки, совпадение шумного RAW и восстановленного RGB включительно по исследуемый кадр, неизменный мир метки, новые собственные 24-позные экспозиции, а также причинные входы всех сенсоров. Датчики RSfull поступают асинхронно и имеют те же задержки, что в исходной сборке.",
            "",
            f"Механический контроль оставил изображения на штатных тактах и на 15 тактов отключил только начавшуюся направленную коррекцию. На 04 он ухудшил слежение на {num(pcb['max_absolute_tracking_worsening_px'])} исходных px на {pcb['n_joint_visible']} совместно видимых центрах. Относительно штатного потеряна видимость на {', '.join('f'+str(i) for i in pcb['lost_centers'])}. На 01 отключение изменило проекцию на {num(pca['peak_trajectory_delta_px'])} px, но подводило её ближе к заданному направлению (максимальное улучшение ошибки {num(pca['max_absolute_tracking_improvement_px'])} px, максимальное ухудшение {num(pca['max_absolute_tracking_worsening_px'])}). Краткое запаздывание конкретного решения может повредить даже там, где иной закон управления в данной сцене был бы предпочтительнее. Приведённые индивидуальные сроки относятся к исполнению данного RSfull против его собственного неизменённого близнеца.",
            "",
            f"Времена host для опытных ветвей измерены при воспроизведённом нативном графике. В отдельных тактах приходилось дождаться готовности собственного физического RGB (максимум {num(max_wait)} мс после входа в опрос по всем вмешательствам). Источник исходного естественного host-возраста, все задержки и потерянные центры сохранены в results.json.",
            "",
            "Первый неизменённый клон закончился технической ошибкой при последнем неприменяемом вызове менеджера команд после 124 актов. Его лог сохранён, изменён только пустой терминальный слот. Все четыре повторных клона проверены против собственных исходных физических записей. Два новых U-индекса и отсутствие запуска на двух новых состояниях сохранены. У f48 одного исторического маршрута совпал номер с прежним опытом на другой, сжатой голове.",
            "",
            "[Доэкспериментальная регистрация](REGISTRATION.md) · [Назначения](design.json) · [Все центры и моторные дозы](results.json) · [Технический журнал](technical-recovery/README.md) · [Исходная полно-сенсорная сборка](../north-star-native-full-proprioception-dev-v1/README.md)"]
    return "\n".join(lines)+"\n"

if __name__=="__main__":print(summarize(),end="")
