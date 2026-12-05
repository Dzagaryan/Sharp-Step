"""Build the native report and reconcile its primary outputs with the separate audit."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
ARMS = ("Sm6", "Sm6x", "Pm6", "Pm6x")
PAIRS = (("Sm6","Sm6x","Sm6"), ("Pm6","Pm6x","Pm6"), ("Sm6x","Pm6x","Pm6x_vs_Sm6x"))
LABEL = {"Sm6":"S, штатная", "Sm6x":"S, ускоренная", "Pm6":"P, штатная", "Pm6x":"P, ускоренная"}


def read(path):
    return json.loads(path.read_text())


def num(value, digits=3):
    if value is None:
        return "—"
    return f"{value:.{digits}f}".replace(".", ",")


def field(row):
    return f"{num(row['p50'])} / {num(row['p95'])}"


def frac(x, n):
    return f"{x}/{n}"


def table(lines, headings, rows):
    lines.extend(("", "| " + " | ".join(headings) + " |", "|"+"|".join(["---"]*len(headings))+"|"))
    for row in rows:
        assert len(row)==len(headings)
        lines.append("| "+" | ".join(str(cell) for cell in row)+" |")


def write():
    results=read(ROOT/"results.json")
    groups=results["groups"]
    counts=results["counts"]
    design=read(ROOT/"design.json")
    routes=[results["routes"][name] for name,_ in design["assignments"]]
    audit=read(ROOT.parent/"north-star-acquisition-confirm-audit-v1/results.json")
    n=len(routes)
    lines=["# Проверка общей виртуальной камеры на двенадцати новых состояниях Go2","",
           f"Выполнены {counts['live']} полных проходов камеры и привода и {counts['clock']} отдельных вмешательств по задержке торможения. "
           "На каждом исходном состоянии повторены оба варианта камеры и оба источника для красного и зелёного сигнала. "
           "Четыре скорости 0,34–0,58 м/с, разные фазы появления сигнала внутри периода видео, шесть левых и шесть правых поворотов. "
           "Оба метода получают измерения IMU, суставов и контактов. P также знает ранее выданный план поворота и может назначить другую выдержку. "
           "Четыре сборки используют 384×216, глобальный затвор с общей фазой −6 мс, 24 подвыборки экспозиции, один Photon и один детектор. "
           "Подготовка псевдослучайных отсчётов и полосовое накопление яркости изменяют затраты CPU на получение виртуального кадра.",
           "", "## Что меняется на приводе","",
           "Первичный показатель — 95-й процентиль возраста от общего планового центра до фактической записи суста́вных целей с квитанцией получения конкретного RGB. "
           f"Для каждой сборки это все {groups['Sm6']['stop']['assigned']} запланированных STOP-кадра. "
           "Нижняя одновременная доверительная граница получена из 20 000 парных перевыборок двенадцати маршрутов с поправкой на три сравнения. "
           "В таблице положительный знак означает ускорение, значение в мс."]
    contrasts=[]
    for ref,test,slot in PAIRS:
        row=audit["stop"]["contrasts"][f"{ref}/{test}"]
        src=groups[ref]["stop"]["motor"]["common"]["p95"]
        dst=groups[test]["stop"]["motor"]["common"]["p95"]
        assert abs(src-dst-row["point"])<1.e-5
        counts_by_slot=[" / ".join(str(sum(len(r["slots"][slot+"/"+k][c]) for r in routes)) for c in ("earlier","same","later","unpaired")) for k in ("stop","go")]
        contrasts.append([LABEL[ref]+" → "+LABEL[test],num(row["point"]),num(row["simultaneous_lower"]),frac(row["individual_5ms"],n),
                          num(audit["go"]["contrasts"][f"{ref}/{test}"]["point"]),*counts_by_slot])
    table(lines,["С исходной на целевую сборку","STOP, выигрыш p95","STOP, нижняя граница","Маршруты STOP с ≥5 мс","GO, выигрыш p95","Кадр раньше / тот же такт / позже / пропуск, STOP","То же, GO"],contrasts)
    cmd=audit["stop"]["command_vs_best_sensor"]
    backend="прошла" if audit['stop']['backend_5ms'] else "не прошла"
    lines += ["",f"Общая камера {backend} заранее установленную проверку нижней границы ≥5 мс для обоих источников. "
              f"Для отдельного эффекта плана против быстрейшей сенсорной базы точка {num(cmd['point'])} мс, нижняя граница {num(cmd['lower'])} мс. "
              "Цифры относятся к этому CPU-тракту симулятора. Выигрыш самого захвата переносится на обе сравниваемые системы.",
              "", "## От экспозиции до физического ответа","",
              "Медиана / p95 в миллисекундах. Оптическое закрытие интерполировано по монотонным часам между соседними 200-Гц состояниями. "
              "Последний отсчёт означает первый шаг, где все позы экспозиции уже доступны. Нативное время считает симуляционные шаги. "
              "Возраст от общего центра включает обслуживание контроллером и реальную запись в мотор. Подготовка PRE выполняется до получения светового массива."]
    timing=[]
    stages=[]
    actions=[]
    quality=[]
    for a in ARMS:
        s=groups[a]["stop"]
        g=groups[a]["go"]
        other=audit["stop"]["arms"][a]
        assert s["acks"]==other["ack"] and s["timely"]==other["timely"] and s["supported"]==other["supported"]
        assert s["within6"]["final_to_publish"]==other["before_6ms"]
        st=s["stages"]; m=s["motor"]; cap=s["assigned"]
        timing.append([LABEL[a],field(st["final_to_publish"]),field(st["close_to_publish"]),field(m["center"]),field(m["common"]),
                       field(m["observed"]),field(m["native"]),frac(s["within6"]["final_to_publish"],cap),
                       frac(s["within6"]["close_to_publish"],cap),frac(s["in_period_common"],cap)])
        stages.append([LABEL[a]]+[field(st[k]) for k in ("final_to_linear","linear_to_raw","raw_to_enhanced",
                        "enhanced_to_decision","decision_to_publish","read_noise_prepare_ms","read_noise_wait_ms")])
        brakes=[r["arms"][a+"/stop"] for r in routes]
        actions.append([LABEL[a],frac(s["first_stops"],n),frac(s["timely"],n),frac(sum(x["budget"]["positive_control"] for x in brakes),n),
                        frac(s["false_cases"],n),frac(g["false_cases"],n),num(s["native_event_p95"]),
                        frac(s["acks"],cap),num(s["fps_range"][0],2)+"–"+num(s["fps_range"][1],2)])
        for image in ("raw","available"):
            q=s["quality"][image]
            quality.append([LABEL[a],"RAW" if image=="raw" else "после Photon",frac(s["supported"],n),s["eligible"],num(q["epe"],5),
                            num(100*q["retention"],2) if q["retention"] is not None else "—",num(q["full_db"]),num(q["crop_db"])])
    table(lines,["Сборка, STOP","Последний отсчёт → публикация","Закрытие → публикация","Свой плановый центр → привод","Общий центр → привод",
                 "Свой наблюдаемый центр → привод","Свой нативный центр → привод","Публикация ≤6 мс от последнего отсчёта",
                 "≤6 мс от закрытия","Привод ≤33,33 мс от общего центра"],timing)
    table(lines,["Сборка, STOP","Последний отсчёт → линейный RGB","Линейный RGB → RAW","RAW → улучшение",
                 "Улучшение → решение","Решение → публикация","Подготовка шума","Ожидание подготовленного шума"],stages)
    table(lines,["Сборка","Распознан STOP","Вовремя по физическому дедлайну","Маршруты, где подавление тормоза стоило >5 см",
                 "Ложный или преждевременный STOP на красном","Ложный STOP на зелёном","Событие → привод, p95 нативных мс",
                 "Доставлено приводам на STOP","Фактические FPS, STOP"],actions)
    lines += ["", "На один вариант приходится один независимый сигнал на маршрут. Даже при 12 из 12 успешных реакций нижняя односторонняя 95%-я биномиальная граница составила бы около 77,9% при одинаковой вероятности успеха. Для нуля ложных реакций из 12 верхняя граница составила бы около 22,1%. Оценки для разных скоростей по отдельности ещё менее точны.", "", "## Оптика и условия наблюдаемости","",
              "Для каждой сборки в каждом маршруте сравниваются одни и те же 12 кадров до сигнала с резким эталоном и глубиной на своём времени съёмки. "
              "EPE и удержание усредняются по маршрутам с ближними опорами. PSNR усредняется по всем двенадцати. "
              "Кадры и исполнения внутри маршрута разделяют одну траекторию и не являются независимыми наблюдениями."]
    table(lines,["Сборка","Изображение","Маршруты с ближней опорой","Ближние опоры","EPE, px192","Удержание, %","PSNR, дБ","PSNR crop8, дБ"],quality)
    q=audit["stop"]["contrasts"]["Sm6x/Pm6x"]["quality"]
    eq=q["epe"]
    interval="—" if eq["ci95"] is None else "[" + ", ".join(num(val,5) for val in eq["ci95"]) + "]"
    lines += ["",f"При одинаковой ускоренной камере вклад плана в EPE равен {num(eq['mean'],5)} px192 на {eq['n']}/{n} маршрутах с общей опорой, "
              f"95%-й интервал {interval}. Изменение удержания {num(100*q['retention']['mean'],2) if q['retention']['mean'] is not None else '—'} п.п., "
              f"полного PSNR {num(q['full_db']['mean'])} дБ и PSNR crop8 {num(q['crop_db']['mean'])} дБ. "
              "Порог оптической части проекта требует преимущества EPE ≥0,020 px192 при допустимых потерях удержания до 3 п.п. и обоих PSNR до 0,1 дБ.",
              "", "## Каждое исходное состояние","",
              "В столбце тактов порядок S штатная, S ускоренная, P штатная, P ускоренная. Прочерк означает отсутствие зарегистрированного торможения. "
              "Последний столбец даёт допустимый и первый недопустимый проверенный возраст события по критерию дополнительных 5 см. "
              "Если даже полное подавление не превысило 5 см, маршрут сохраняется в знаменателе и не получает зачет по своевременности."]
    rr=[]
    for route in routes:
        arms=route["arms"]; specs=route["state"]; a=[arms[k+"/stop"] for k in ARMS]
        delta=[a[i]["motor"]["common"]["p95"]-a[j]["motor"]["common"]["p95"] for i,j in ((0,1),(2,3),(1,3))]
        b=a[0]["budget"]
        tick=" / ".join(str(x["brake"]["tick"]) if x["brake"] else "—" for x in a)
        arrive=" / ".join(num(x["brake"]["native_event_ms"],1) if x["brake"] else "—" for x in a)
        roll=" / ".join(num(x["budget"]["extra_cm"],1) for x in a)
        rr.append([specs["clip_id"].rsplit("-",1)[1],route["branch"],num(specs["speed"],2),num(specs["cue_offset_from_zero_phase_ms"],2),
                   *[num(v) for v in delta],a[0]["quality"]["eligible"],tick,arrive,roll,num(b["omit_extra_cm"],1),
                   num(b["tested_safe_event_age_ms"],1)+" / "+num(b["first_unsafe_event_age_ms"],1) if b["positive_control"] else "нечувствителен"])
    table(lines,["Состояние","Поворот","м/с","Фаза сигнала, мс","Выигрыш камеры S, мс","Выигрыш камеры P, мс","Выигрыш P относительно S, мс",
                 "Опоры","Первый STOP, такт","Сигнал → тормоз, мс","Доп. выкат, см","Полное подавление, см","Допустимый / первый недопустимый возраст, мс"],rr)
    lines += ["", "## Целостность данных","",
              f"Каждое из {counts['frames']} запланированных изображений проверено повторным оптическим рендером из собственной физической позы. "
              f"Проверены {counts['optical_samples']} световых отсчётов, {counts['exact_linear']} полных линейных изображений float64, "
              f"{counts['exact_raw']} исходных шумных кадров и {counts['exact_enhanced']} результатов Photon. Получено моторных квитанций — "
              f"{counts['delivered']}. Записей 12D актора в видеопроходах — {counts['live_actor_writes']}, в калибровках — {174*counts['clock']}. "
              f"Траектория тела, 12 суставных целей и выход актора воспроизведены в соответствующей ветви дозы с точностью до байта для "
              f"{counts['exact_physics_twins']}/{counts['live']} исполнений. Проверено {counts['physically_checked_prefix_pairs']} пар префиксов до первой расходимости сцен или двигательных команд.",
              "",f"Геометрическая проверка пути камеры и коллайдеров пройдена в {counts['geometry_valid_live']}/{counts['live']} видеопроходах и "
              f"{counts['geometry_valid_clock']}/{counts['clock']} вмешательствах. Ускоренное накопление приняло {counts['strip_groups']} причинно доступных групп подвыборок. "
              f"Число тайлов с резервным путём генератора шума — {counts['noise_fallback_tiles']}, кадров с резервным назначением выдержки — {counts['programming_fallback_frames']}. "
              "Контроллер использовал выделенные CPU 8/9, общий фильтр — CPU 10, накопление — 0/2/4/6/12/14, шум — 16–21 и 22. "
              "Регистрация сохраняет соответствие CPU и физических ядер. Нативные измерения шли последовательно по заранее записанному порядку.",
              "", "[Первоначальная регистрация](REGISTRATION.md) · [Все 240 назначений](design.json) · [Фактические начальные состояния, физика и модели актора](worlds.json) · [Подробные результаты](results.json) · "
              "[Входы PRE и POST](INPUTS.md) · [Видимость сигнала и первое торможение](EVENTS.md) · [Покадровые данные](scores-live) · [Физическая калибровка каждого пути](CALIBRATION.md) · "
              "[Независимый статистический отчёт](../north-star-acquisition-confirm-audit-v1/README.md) · [Совпадение независимой регенерации](reproduction.json) · [Возобновление офлайн-процесса](OFFLINE.md) · [Повторить проверку](reproduce.sh)"]
    (ROOT/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    write()
