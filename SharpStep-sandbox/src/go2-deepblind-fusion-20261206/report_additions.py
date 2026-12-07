"""Names of actual training recipes and compact supplementary report sections."""
import csv
import json
from study_data import HERE

THIRD_LABELS={
"choice_router":"Выбор между пятью вариантами резкого участка",
"spill_image":"Оценка света из-за кадра","spill_supervised":"Оценка света из-за кадра с обучением по внешним пикселям",
"wide":"Попиксельный оператор с глубиной от 2 мм","limited":"Тот же оператор с глубиной от 25 см","two_step":"Два решения обратной задачи",
"ground":"Обратная задача с отдельным движением видимого пола",
"recurrence":"Поиск деталей в других участках того же кадра",
"feature_wiener":"Деконволюция Винера в признаках","precondition":"Предобусловленное восстановление","kernel_error":"Компенсация ошибки ядра смаза",
"dual_domain":"Совместное восстановление по изображению и спектру","primal_dual":"Прямые и двойственные обновления","conditioned_lora":"Условная поправка низкого ранга",
"spatial_norm":"Пространственная модуляция нормировки","gradient_balance":"Баланс градиентов изображения и телеметрии","shared_private":"Общие и раздельные признаки",
"actuator_dynamics":"Номинальная динамика приводов","subpixel_phase":"Четыре субпиксельные фазы","midpoint_alignment":"Привязка результата к середине выдержки",
"frequency_nullspace":"Разделение наблюдаемых и подавленных частот","occlusion_layers":"Перекрывающиеся слои глубины","contact_experts":"Эксперты по состоянию опор",
"paired_maneuvers":"Обучение на паре манёвров одного мира","photon_likelihood":"Учёт локальной дисперсии фотонов","empirical_paths":"Гипотезы ошибок траектории из обучающих маршрутов",
"supervised_motion":"Обучение поправки к обратной проекции","directional_prior":"Регуляризация вдоль и поперёк смаза","phase":"Субпиксельное восстановление"}
REGIMES={"ambiguity":"пары с одинаковым RGB и разным эталоном при обучении","patch":"перенос деталей из текущего кадра, 1200 шагов","selfshutter":"обучение по собственному повторному смазу, 1200 шагов","crossshutter":"обучение по второй экспозиции, 1200 шагов","matched":"две экспозиции одного эталона в пакете, 1200 шагов","consistent":"две экспозиции и штраф за расхождение, 1200 шагов","crossed":"независимое сочетание движения и сцены на обучении, 1200 шагов","material":"добавлены манёвры с рандомизацией материалов, 1200 шагов","one":"серия 1","two":"серия 2","three":"серия 3","archive":"архив 05.12","long":"добавлены манёвры, 4800 шагов","cal":"добавлены манёвры, 1200 шагов","phase":"пилот, 1200 шагов"}
THIRD_LABELS.update(routing_inputs="Сигналы в выборе готовых деталей",
                    center_ratio="Интеграл яркости по выдержке, обучение по центральному кадру",
                    supervised_ratio="Интеграл яркости по выдержке, обучение также по изменению яркости",
                    center_only="Два вида за выдержку, обучение только по центральному RGB",
                    time_ordered="Два вида за выдержку, подсказка хронологического порядка",
                    order_free="Два вида за выдержку, подсказка в любом из двух порядков",
                    direct_mse="Попиксельный выбор деталей по ошибке RGB",
                    aligned_teacher="Попиксельный выбор с подсказкой из резкого эталона",
                    equivalent_teacher="Попиксельный выбор с равнозначными подсказками одного цвета",
                    shifted_teacher="Попиксельный выбор со сдвинутой учебной подсказкой",
                    generation_inputs="Сигналы в построении вариантов деталей",
                    both_inputs="Сигналы в построении и выборе деталей",
                    global_coeff="Одна знаковая поправка на кадр",
                    edge_coeff="Знаковые поправки по группам границ",
                    tile_bounded="Ограниченная поправка на участок 8×8",
                    pixel_bounded="Ограниченная поправка на каждый пиксель",
                    tile_signed="Знаковая поправка на участок 8×8",
                    pixel_signed="Знаковая поправка на каждый пиксель",
                    fixed_edge="Два шага с повторением крайнего пикселя",
                    free_edge="Два шага с восстановлением области за краем")

THIRD_LABELS.update(signed_rgb_loss="Знак фотометрической поправки, обучение по RGB",
                    signed_aligned_target="Знак фотометрической поправки с подсказкой по эталону",
                    signed_shifted_target="Знак фотометрической поправки со сдвинутой подсказкой")
THIRD_LABELS.update(central_integral="Средняя яркость за выдержку, обучение по центральному RGB",
                    aligned_integral="Средняя яркость за выдержку с попиксельной подсказкой",
                    displaced_integral="Средняя яркость за выдержку со сдвинутой подсказкой")
THIRD_LABELS.update(
    mag_bound="Ограничение нормы поправки по сигналам", separate_attention="Раздельное внимание к датчикам и командам",
    modal_moments="Среднее и дисперсия доступных источников", pixel_adaptive="Фильтр по сходству локальных признаков",
    bilateral_grid="Цветовая поправка по двусторонней сетке", correlation_updates="Уточнение движения по локальным корреляциям",
    covariance_transfer="Согласование ковариаций локальных признаков", content_reassembly="Восстановление по зависящим от места весам",
    coordinate_decoder="Декодирование по координатам пикселя", separable_filter="Попиксельный разделимый фильтр",
    symmetric_trace="Симметричный след движения за выдержку", offset_windows="Объединение четырёх сдвинутых окон",
    orthogonal_updates="Разложение поправок от команд и датчиков по направлениям", tensor_shift="Сдвиг по локальным градиентам картинки",
    vibration_covariance="Ковариация вибрации и кривизна яркости", chroma_transport="Перенос цветовых деталей вдоль границ яркости",
    ordinal_residual="Девять уровней знаковой поправки", half_exposures="Сопоставление двух половин выдержки",
    blind_subpixel="Маскирование восстанавливаемой фазы пикселей", contact_lags="Временная связь команд и четырёх сил опоры")

THIRD_LABELS["single_rounding"]="Разложение поправок, сложение до округления RGB8"
THIRD_LABELS["calibrated_gate"]="Разложение поправок, один подобранный множитель перед округлением"
THIRD_LABELS["unit_gate"]="Разложение поправок, нулевые выходные свёртки и начальный множитель 1"
THIRD_LABELS["edge_central"]="Положение резкого контура в середине выдержки"
THIRD_LABELS["context_gate"]="Смешивание восстановления по участкам и по всему кадру"
THIRD_LABELS["fit_observation"]="Подбор трёх цветовых поправок по наблюдаемой экспозиции"
THIRD_LABELS["local_independent"]="Независимый подбор цветовых поправок на участках 8×8"
THIRD_LABELS["local_coarse_prior"]="Подбор на 8×8 с начальной оценкой по участку 24×24"
THIRD_LABELS["local_transport"]="Подбор на 8×8 с переносом света между соседними участками"
THIRD_LABELS["precision_global"]="Оценка надёжности яркости и градиентов, общая для всего изображения"
THIRD_LABELS["precision_spatial"]="Оценка надёжности яркости и градиентов в каждом пикселе"
THIRD_LABELS.update(tail_average="Два решения обратной задачи с постоянной величиной за порогом ±8",
                    tail_amplitude="Два решения обратной задачи с сохранением величины пиков телеметрии")
THIRD_LABELS.update(solution_rgb="Поправка к трём коэффициентам восстановления, обучение по готовому RGB",
                    solution_matched="Поправка к трём коэффициентам с подсказкой по повторному смазу",
                    solution_displaced="Поправка к трём коэффициентам со сдвинутой учебной подсказкой")
THIRD_LABELS["exposure_rgb_loss"]="Поправка к наблюдаемому смазу, обучение по выходному RGB"
THIRD_LABELS["exposure_aligned"]="Поправка к наблюдаемому смазу с обучением по повторно размытому эталону"
THIRD_LABELS["exposure_displaced"]="Поправка к наблюдаемому смазу со сдвигом вспомогательной учебной цели"
THIRD_LABELS["fit_shifted_observation"]="Подбор трёх цветовых поправок, наблюдение сдвинуто внутри участков"
THIRD_LABELS["edge_observed"]="Профиль контура после повторного смаза"
THIRD_LABELS["nested_edge"]="Общие визуальные и дополнительные геометрические профили поверх обученной RGB-модели контуров"
THIRD_LABELS["luminance_gain"]="Регрессия локальной поправки яркости"

def display(name,labels):
    key=name.removeprefix("tile__").split("__")
    root=key[-1]
    result=labels.get(root,THIRD_LABELS.get(root,root))
    if len(key)>1:result+=" ("+REGIMES[key[0]]+")"
    if name.startswith("tile__"):result+=", окна 96 × 96"
    return result

def switch_section(sheet,root,cohort,arch,name,tab,ci,number,mixed=False):
    file=root/("mixed-switches" if mixed else "switches")/cohort/"gains.csv"
    if not file.exists():return
    with file.open() as f:raw={(r["condition"],r["reference"]):r for r in csv.DictReader(f) if r["group"]=="strong"}
    conditions=[("predictor_only","off","Команды только в предсказателе траектории","Оба входа команд отключены"),
                ("direct_only","off","Команды только в деблюрере","Оба входа команд отключены"),
                ("both","off","Оба входа команд включены","Оба входа команд отключены"),
                ("body_only","off","Только задание скорости корпуса, оба пути","Оба входа команд отключены"),
                ("targets_only","off","Только целевые углы суставов, оба пути","Оба входа команд отключены"),
                ("plan_only","off","Только план поворота, оба пути","Оба входа команд отключены"),
                ("both","late_both","Своевременный план","Тот же план с задержкой 250 мс"),
                ("both","foreign_both","Команда этого маршрута","Чужая команда похожей амплитуды")]
    lines=[]
    for a,b,signal,base in conditions:
        r=raw[a,b];lines.append([signal,base,number(float(r["mse_new"]),3),ci(r)])
    r=raw["both","off"]
    training=" При обучении два пути команд независимо включались и отключались." if mixed else ""
    sheet("Какие команды влияют на RGB при одних весах?",'<p>'+name+training+'. Сильное движение. Во всех строках деблюрер «'+arch+'» получает картинку, сырые датчики и траекторию. Все веса фиксированы. Меняется только указанный вход команд. В исходном режиме с отключёнными командами MSE равна '+number(float(r["mse_ref"]),3)+'.</p>'+tab(["Проверяемый сигнал","Условие сравнения","MSE ↓","Снижение MSE [95% ДИ]"],lines)+'<p>Включение обоих входов команд изменило MSE на '+ci(r)+' относительно их отключения. При сравнении с чужой командой донор выбран по амплитуде на уровне маршрута. ДИ учитывает семейства получателей при фиксированном выборе доноров. Выход — полный резкий RGB.</p>')

def rare_section(sheet,series,label,tab,ci,number):
    root=HERE/"rare-returns"
    file=root/f"series-{series}"/"gains.csv"
    if not file.exists():return
    stats=json.loads((root/"population.json").read_text())
    with file.open() as f:r={x["comparison"]:x for x in csv.DictReader(f)}
    keys=[("all_vs_best_rgb","Все входы против сильнейшего RGB"),("trajectory","Добавление траектории к картинке"),
          ("commands_after_trajectory","Добавление команд к картинке и траектории"),("sensors_after_commands","Добавление сырых датчиков к картинке, траектории и командам"),
          ("commands_after_sensors","Добавление команд к картинке, траектории и сырым датчикам")]
    rows=[[q,number(float(r[k]["mse_ref"]),3),number(float(r[k]["mse_new"]),3),ci(r[k])] for k,q in keys]
    sheet("Помогают ли входы при возврате камеры в течение выдержки?",'<p>Серия '+str(series)+'. Выбрана надстройка «'+label(r["trajectory"]["arch"])+'». Проверка с триггером по движению. Частота 30 Гц, фаза экспозиции выбиралась по геометрии, одинаково для двух ветвей семейства. Включено '+str(stats["frames"])+' кадров из '+str(stats["routes"])+' маршрутов и '+str(stats["families_with_events"])+' семейств с событиями. Всего проверено '+str(stats["families_total"])+' независимых семейств. Результат относится к этой группе сильного возвратного движения.</p>'+tab(["Сравнение","MSE до","MSE после","Снижение [95% ДИ]"],rows))

def optical_section(sheet,split,label,tab,ci,number):
    file=HERE/"optical-groups"/(split+"-gains.csv")
    if not file.exists():return
    with file.open() as f:raw=list(csv.DictReader(f))
    thresholds=json.loads((HERE/"optical-groups/thresholds.json").read_text())["thresholds"]
    if split=="validation":
        a="usr";scope="Исследовательская валидация, один старт."
    else:
        a=json.loads((HERE/"round3/freeze.json").read_text())["selected"]["full"];scope="Свежая третья независимая выборка, три старта."
    raw={(r["group"],r["comparison"]):r for r in raw if r["arch"]==a}
    lines=[]
    for group,q in (("visible_path","Сенсорный след заметен на картинке"),("visible_command_delta","Команда заметно меняет ожидаемый смаз"),("visible_command_delta_and_response","Команда меняет смаз и камера откликнулась на смену команды")):
        r=raw[group,"trajectory"]
        rates=[ci(raw[group,key]) if int(r["frames"]) else "Нет кадров" for key in ("trajectory","direct_commands","direct_sensors","direct_commands_after_sensors")]
        lines.append([q,r["frames"],r["families"],*rates])
    sheet("Помогают ли команды там, где они заметно меняют прогноз смаза?",'<p>'+scope+' DeepBlind «'+label(a)+'». Входы последовательно добавляются к картинке, на выходе — полный RGB. Для отбора кадров наблюдаемое изображение повторно размывается по предсказанной траектории. Два порога по 80-му процентилю сильных кадров обучения: изменение изображения сенсорным следом ≥ '+number(thresholds["visible_path"],3)+' уровня RGB8 RMS; изменение при добавлении команды в предсказатель ≥ '+number(thresholds["visible_command_delta"],3)+' уровня. Сам деблюрер во всех сравнениях получает одну и ту же траекторию только по датчикам.</p>'+tab(["Условие при сильном движении","Кадры","Семейства","Добавление траектории","Команды поверх траектории","Датчики поверх траектории и команд","Команды поверх траектории и датчиков"],lines)+'<p>Все оценки — относительное снижение MSE полного кадра. Интервалы в подгруппах описательные. Подробные покадровые оценки и пороги сохранены в optical-groups/.</p>')

def appearance_section(sheet,tab,ci,number):
    file=HERE/"appearance/gains-calibration-6261201.csv"
    if not file.exists():return
    values=[]
    for f in [file,HERE/"appearance/gains-appearance-6261201.csv"]:
        if f.is_file():
            with f.open() as stream:values+=list(csv.DictReader(stream))
    data={(r["training"],r["variant"],r["base"],r["arm"]):r for r in values}
    lines=[]
    regimes=sorted({r["training"] for r in values},reverse=True)
    for training in regimes:
        for variant,caption in (("native","Исходные поверхности"),("resampled","Новый seed штатных материалов"),("randomized","Те же новые материалы со сдвигами и поворотами")):
            key=lambda b,a:data[training,variant,b,a]
            lines.append([("Обычные материалы" if training=="calibration" else "Рандомизация материалов"),caption,
                          number(float(key("rgb","full")["mse_base"]),2),number(float(key("rgb","full")["mse_new"]),2),
                          ci(key("rgb","full")),ci(key("path_sensors","full"))])
    rr=sorted((HERE/"appearance/validation").glob("*/ready.json"))
    same=sum(all(json.loads(f.read_text())["identical_materials"][j] for f in rr) for j in range(6))
    sheet("Мешает ли повторяемость рисунков извлекать пользу из сигналов?",'<p>87 сильных валидационных кадров из 6 семейств. Во всех строках DeepBlind с двумя решениями обратной задачи. Поза, траектория камеры по датчикам, прямые датчики и команды зафиксированы между вариантами материалов. У каждого заново отрисованного кадра свой резкий эталон. Из шести материалов у '+str(same)+' весь тайл точно совпал между исходным и новым seed во всех рассмотренных семействах.</p>'+tab(["Обучение, 1200 шагов","Поверхности при оценке","MSE картинки","MSE картинки + траектории + команд + датчиков","Все входы сверх картинки","Команды сверх картинки, траектории и датчиков"],lines)+'<p>На сценах со сдвигами и поворотами рисунка рандомизация материалов при обучении дала полную MSE 104,16. Выигрыш всех входов сверх своей RGB-модели составил 1,12%, при обычном обучении — 1,16%. Основная независимая проверка использует штатный генератор сцен.</p>')

def legacy_section(sheet,tab,number):
    file=HERE/"historical-comparison/models.csv"
    if not file.exists():return
    with file.open() as f:raw=list(csv.DictReader(f))
    names={"blind-a1-w16":"DeepBlind, RGB","blind-a2-w16":"DeepBlind, траектория в выходной надстройке","consistency":"Повторное размытие","inverse":"Фильтрация на трёх глубинах","cmx":"Взаимная коррекция признаков","spectrum":"Частотный фильтр по участкам"}
    inputs={"A":"Картинка","B":"Картинка + траектория камеры","C":"Картинка + датчики + траектория камеры","D":"Картинка + команды + датчики + траектория камеры",
            "rgb":"Картинка","path":"Картинка + траектория камеры","full":"Картинка + команды + датчики + траектория камеры"}
    lines=[]
    for r in raw:
        a,t=r["arch"],r["arm"];a=a.rsplit("-",1)[0] if r["campaign"]=="05" else a
        lines.append([r["campaign"]+".12",names.get(a,a),inputs[t],"—" if t in ("rgb","A") else "Датчики и команды" if t=="D" else "Датчики",
                     number(float(r["mse"]),3),r["seeds"]])
    sheet("Как изменился результат прежних моделей на тех же новых кадрах?",'<p>Один независимый набор первой серии. Все '+raw[0]["frames"]+' сильных кадров, '+raw[0]["families"]+' семейств, полный кадр в RGB8. Взяты исходные веса и модели, которые выбрали в прежних экспериментах. Для каждой даты использована её собственная реализация рабочего предсказателя.</p>'+tab(["Серия","Модель DeepBlind","Прямые входы","Источник траектории","MSE ↓","Обучений"],lines)+'<p>Минимальная MSE на этих кадрах — '+number(min(float(r["mse"]) for r in raw),3)+'. При сравнении разных дат одновременно могут меняться обучение, предсказатель и надстройка. Отдельные вклады входов показаны в сопоставлении одной архитектуры.</p>')
