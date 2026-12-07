"""Research diagnostics for a single source, its timing, and downstream RGB quality."""
import csv
import json
from study_data import HERE

def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))

def paired_plan_section(sheet, tab, ci, num):
    for cohort, desc in (("prospective-1", "Исследовательская проверка на первом наборе."),
                         ("prospective-2", "Повторение по заранее записанным правилам на втором наборе.")):
        dest = HERE / "paired-plans" / cohort
        if not (dest / "gains.csv").is_file():
            continue
        coverage = json.loads((dest / "coverage.json").read_text())
        stats = {(r["group"], r["condition"]): r for r in rows(dest/"gains.csv")}
        table = []
        windows = (("identical_before", "До начала, побитно совпадающие пары"),
                   ("strong_onset", "Сильное движение, первые 100 мс"),
                   ("strong_active", "Сильное движение, с 100 мс до конца действия"))
        for key, name in windows:
            both = stats[key, "swap_both"]
            if int(both["frames"]):
                table.append([name, both["frames"], both["families"], ci(stats[key, "swap_direct"]),
                              ci(stats[key, "swap_predictor"]), ci(both)])
        early = stats["identical_before","swap_both"]
        case = ("При обмене планами до начала движения выход изменился на "
                + num(float(early["output_change_rms"]),3) + " уровня RGB8 RMS, а средняя ошибка практически совпала. "
                if int(early["frames"]) else "")
        identity=dest/"identity-check.json"
        if identity.is_file():
            audit=json.loads(identity.read_text())
            n=audit["checked_directions"]
            if n and all(v==n for v in audit["equal"].values()):
                case+="В "+str(n)+" встречных подстановках совпал каждый рабочий вход с естественным входом второй ветви, включая предсказанную траекторию. Два плана до начала переставляют местами два прогноза при одном резком эталоне. "
        sheet("Когда верное направление поворота помогает восстановить кадр?",
              "<p>"+desc+" DeepBlind с частотным фильтром по участкам. На вход деблюрера поступают картинка + траектория камеры + команды + датчики. Траекторию предсказывают по датчикам и командам. В паре маршрутов при одинаковом мире контроллер передаёт разные планы поворота. Меняем только заданную скорость поворота в пакете, сохраняя исходные времена и остальные сигналы. Во всех сравнениях одни веса, три старта обучения.</p>"
              +tab(["Момент закрытия затвора","Кадры","Семейства","Верный план только в деблюрере¹","Верный план только в предсказателе¹","Верный план в обоих путях¹"],table)
              +"<p>¹ Снижение MSE полного кадра при возвращении верного плана вместо чужого в указанном пути, с парным 95%-м ДИ. В остальных путях план всё время верен. Для "+str(coverage["strict_negative_pairs"])+" пар до начала движения побитно совпали смазанные кадры, резкие эталоны, сырые датчики и прочие команды. "+case+"Величина эффекта после начала относится к кадрам с уже полученным пакетом и сильным движением. Полные результаты по временным окнам сохранены в paired-plans/"+cohort+"/gains.csv.</p>")

def sensor_section(sheet, tab, ci, num):
    base = HERE / "signal-response"
    recipes = ("one__spectrum","long__usr")
    if not all((base/k/"manifest.json").is_file() for k in recipes):
        return
    interventions = [{r["condition"]: r for r in rows(base/k/"interventions.csv")} for k in recipes]
    table = []
    for key, caption in (("path","Траектория камеры"),("commands","Все прямые команды"),
                         ("imu","Блок IMU"),("joint_measurements","Измеренные углы и скорости суставов"),
                         ("contact_forces","Силы контакта четырёх лап"),("foot_positions","Положения стоп")):
        a,b = (rr["donor_"+key] for rr in interventions)
        table.append([caption, num(100*float(a["fraction_changed"]),2)+"%", ci(a),
                      num(100*float(b["fraction_changed"]),2)+"%", ci(b)])
    freq = rows(base/recipes[0]/"frequency.csv")
    fine = sum(float(r["pct_of_error"]) for r in freq if r["arm"]=="full" and r["band"] in ("details_2px","details_4px"))
    transfer_info=""
    transfer_file=HERE/"optical-transfer/validation.csv"
    if transfer_file.is_file():
        q=next(r for r in rows(transfer_file) if r["band"]=="below_0p20")
        transfer_info=" Для RGB-версии модели обратной задачи приближённая плоская оптика на глубине 1,5 м ослабляет до менее чем 20% амплитуды "+num(float(q["frequency_percent"]),1)+"% локальных гармоник. На них пришлось "+num(float(q["rgb_mse_share_pct"]),1)+"% ошибки этой RGB-модели. Это оценка по локальной геометрии, без моделирования перекрытий объектов."
    scales=HERE/"signal-scale/validation.csv"
    scale_note=""
    if scales.is_file():
        vals=[r for r in rows(scales) if r["condition"]=="no_commands"]
        peak=max(float(r["ideal_gain"]) for r in vals)
        scale_note=("<p>Если для каждой из пяти сетей подобрать единственный коэффициент для её поправки от команд прямо по всем "
                    "эталонам этой валидации, самый большой выигрыш относительно выключенного входа составляет "+num(peak,3)+
                    "%. Это расчёт для линейной смеси двух готовых выходов RGB8 до повторного округления.</p>")
    scaled=HERE/"signal-scale/development/gains.csv"
    if scaled.is_file():
        scores=[r for r in rows(scaled) if r["condition"]=="no_commands" and r["base"]=="mse_off" and r["arm"]=="mse_adjusted_rgb8"]
        bounds=[float(r["gain"]) for r in scores]
        scale_note+=("<p>Коэффициенты с исходных 87 кадров применены без подбора к 1155 сильным кадрам других валидационных маршрутов. "
                     "После ограничения диапазона и округления прирост у пяти сетей составил от "+num(min(bounds),3)+
                     "% до "+num(max(bounds),3)+"% относительно выключенных команд на тех же весах.</p>")
    sheet("Какие входы меняют пиксели и какие уменьшают ошибку?",
          "<p>87 сильных кадров прежней валидации, 6 семейств, один старт обучения. Обе полные модели получают картинку + траекторию камеры по датчикам + команды + сырые датчики. Меняем один источник на запись другого семейства при сходном движении. При подмене одной группы приборов время своего пакета сохраняется. Остальные входы и веса фиксированы. Доля изменений посчитана по отдельным значениям каналов RGB8.</p>"
          +tab(["Подменяемый вход","Частотный фильтр: изменились значения","Частотный фильтр: выигрыш правильного входа, 95% ДИ","Два решения обратной задачи, 4800 шагов: изменились значения","Два решения, 4800 шагов: выигрыш правильного входа, 95% ДИ"],table)
          +"<p>Обе модели реагируют на силы контакта. Интервалы их выигрыша от правильных контактов включают ноль. Сильнее всего обе модели реагируют на подмену траектории. Выигрыш относительно ложной траектории отличается от выигрыша относительно отдельно обученного деблюрера только по картинке.</p><p>У частотного фильтра "+num(fine,2)+"% оставшейся MSE приходится на детали двух первых уровней разложения Хаара (блоки 2 × 2 и 4 × 4)."+transfer_info+"</p>"+scale_note)

def convergence_section(sheet, tab, ci, num):
    path = HERE/"long-budget/validation-gains.csv"
    if not path.is_file():
        return
    raw = rows(path)
    body = []
    by = {(r["split"],int(r["budget_new"]),r["base"],r["arm"]): r for r in raw if r["budget_base"]==r["budget_new"]}
    for split,name in (("historical","Прежняя валидация"),("maneuvers","Новые манёвры")):
        for budget in (1200,4800):
            value = by[split,budget,"rgb","full"]
            body.append([name+" ("+value["frames"]+" кадров)",budget,num(float(value["mse_base"]),3),
                         num(float(value["mse_new"]),3),ci(value),ci(by[split,budget,"path_sensors","full"])])
    sheet("Как влияет четырёхкратное увеличение числа шагов обучения?",
          "<p>DeepBlind с двумя решениями обратной задачи. Одинаковая начальная основа, порядок обучающих примеров, 12 добавленных учебных семейств и один seed. Косинусное расписание растянуто с 1200 до 4800 шагов. Веса выбирались на прежней валидации. Для переноса использованы шесть других валидационных семейств манёвров. Во всех вариантах траекторию предсказывают по датчикам.</p>"
          +tab(["Сильные кадры","Шаги","MSE картинки","MSE картинки + траектории + команд + датчиков","Все входы сверх картинки, 95% ДИ","Команды сверх картинки + траектории + датчиков, 95% ДИ"],body)
          +"<p>На новых манёврах изменение длительности обучения снизило MSE RGB с "+num(float(by["maneuvers",1200,"rgb","full"]["mse_base"]),3)+" до "+num(float(by["maneuvers",4800,"rgb","full"]["mse_base"]),3)+". Выигрыш всех входов сверх своей RGB-модели на тех же манёврах составил "+num(float(by["maneuvers",1200,"rgb","full"]["gain"]),2)+"% при 1200 шагах и "+num(float(by["maneuvers",4800,"rgb","full"]["gain"]),2)+"% при 4800. Все пять наборов входов и прямые сравнения бюджетов сохранены в long-budget/validation-gains.csv.</p>")

def confidence_section(sheet, tab, ci, num):
    root=HERE/"local-confidence"
    if not all((root/k/"gains.csv").is_file() for k in ("historical","maneuvers")):
        return
    by={}
    for split in ("historical","maneuvers"):
        by[split]={(r["base"],r["mode"]):r for r in rows(root/split/"gains.csv")}
    t=[]
    for base,new,caption in (("constant","path","Адаптивное доверие по картинке и траектории сверх постоянного"),
                             ("path","path_commands","Команды сверх картинки и траектории"),
                             ("path_commands","full","Сырые датчики сверх картинки, траектории и команд"),
                             ("path_sensors","full","Команды сверх картинки, траектории и датчиков"),
                             ("full","oracle_tile","Коэффициент по резкому эталону сверх всех рабочих входов")):
        a,b=(by[k][base,new] for k in ("historical","maneuvers"))
        t.append([caption,ci(a),ci(b)])
    best_possible=""
    for stage in (1,2,3):
        file=HERE/"frame-selection-limit"/f"prospective-{stage}-gains.csv"
        if not file.is_file():continue
        measures={(r["reference"],r["model"]):r for r in rows(file)}
        m=measures["best_rgb","best_of_all"]
        best_possible+="<p>Независимый набор "+str(stage)+", "+m["frames"]+" сильных кадров. Если для каждого кадра по известному резкому эталону выбирать готовый ответ с наименьшей ошибкой среди сильнейшей RGB-сети и пяти наборов входов выбранной полной надстройки, снижение MSE относительно сильнейшей RGB-сети составит "+ci(m)+". Это максимальный результат переключения целых кадров для этих весов. Новая сеть может сформировать другой ответ для каждого пикселя.</p>"
    sheet("Помогают ли сырые показания выбрать, где доверять траектории?",
          "<p>В каждой области 24 × 24 смешиваются выходы двух фиксированных DeepBlind с двумя решениями обратной задачи. Первый получает картинку, второй — картинку + траекторию камеры по датчикам. Коэффициент смеси обучен на 12 отдельных семействах. Только выбор коэффициента получает перечисленные дополнительные входы, штатное качество пакетов сохранено. Выход — целый RGB8 кадр.</p>"
          +tab(["Изменение способа выбора коэффициента","Прежняя валидация, 87 кадров / 6 семейств","Манёвры, 1155 кадров / 6 семейств"],t)
          +"<p>В последней строке резкий эталон доступен только для диагностики и определяет коэффициент до округления. На манёврах смена постоянного коэффициента на адаптивный по картинке и траектории дала 0,105%. При добавлении команд сверх датчиков интервал включает ноль. Даже подбор коэффициента каждого участка по эталону дал дополнительно 0,623% относительно полного рабочего варианта. Эти числа относятся к выбранной паре экспертов. Покадровые оценки и веса механизма доверия сохранены в local-confidence/.</p>"+best_possible)

def command_system_contrast(root, arch, reference, arm="full_command_path", filename="all-command-path-vs-rgb.csv"):
    import numpy as np
    from study_data import write_rows
    groups={}
    for r in rows(root/"families.csv"):
        key=r["arch"],r["arm"]
        if r["condition"]=="native" and key in ((arch,arm),(reference,"rgb")):
            groups.setdefault((key,r["group"]),{})[r["family"]]=float(r["mse"])
    result=[]
    for key,group in groups:
        if key!=(arch,arm):continue
        x=groups[key,group];y=groups[(reference,"rgb"),group]
        if x.keys()!=y.keys():raise ValueError("Family mismatch for complete command system")
        names=sorted(x);n=len(names)
        xx=np.array([x[k] for k in names]);yy=np.array([y[k] for k in names])
        boot=np.random.default_rng(126206).integers(n,size=(20000,n))
        lo,hi=np.quantile(100*(1-xx[boot].mean(1)/yy[boot].mean(1)),[.025,.975]) if n>1 else ("","")
        result.append(dict(group=group,arch=arch,reference=reference,families=n,mse_new=xx.mean(),mse_ref=yy.mean(),
                           gain=100*(1-xx.mean()/yy.mean()),low=lo,high=hi))
    if result:write_rows(root/filename,result)
    return next((r for r in result if r["group"]=="strong"),None)

def crossed_section(sheet,tab,num):
    d=HERE/"crossed-exposures"
    if not (d/"validation-gains.csv").is_file() or not (d/"audit.json").is_file():return
    if not (d/"difference-in-gains.csv").is_file():
        from crossed_difference import run
        run()
    info=json.loads((d/"audit.json").read_text())
    diff={(r["base"],r["arm"],r["split"]):r for r in rows(d/"difference-in-gains.csv")}
    values=[]
    def fmt(line):
        return num(float(line["difference_pp"]),3)+" ["+num(float(line["low"]),3)+"; "+num(float(line["high"]),3)+"]"
    for a,b,name in (("rgb","full","Все входы сверх картинки"),("rgb","path","Траектория сверх картинки"),
                     ("path","path_commands","Команды сверх картинки и траектории"),
                     ("path_commands","full","Датчики сверх картинки, траектории и команд"),
                     ("path_sensors","full","Команды сверх картинки, траектории и датчиков")):
        values.append([name,fmt(diff[a,b,"historical"]),fmt(diff[a,b,"maneuvers"])])
    imgs='<div style="display:flex;gap:14px">'+''.join('<div><img width="128" height="96" src="'+(d/"example"/(key+".png")).as_uri()+'"><br><small>'+caption+'</small></div>' for key,caption in (("native","Родной смаз"),("crossed","Смаз от другого движения"),("sharp","Один резкий эталон")))+'</div>'
    r=diff["rgb","full","maneuvers"]
    extra=""
    controlled=HERE/"matched-motion-validation/gains.csv"
    if controlled.is_file():
        source_rows=rows(controlled)
        if source_rows and "independent_family_pairs" in source_rows[0]:
            def controlled_ci(rr):
                return num(float(rr["gain"]),3)+"% ["+num(float(rr["low"]),3)+"; "+num(float(rr["high"]),3)+"]"
            source={(r["training"],r["base"],r["arm"],r["base_condition"]):r for r in source_rows}
            mod="crossed-exposures"
            q=source[mod,"rgb","full","native"]
            path=source[mod,"full","full","path_from_same_scene"]
            cmd=source[mod,"full","full","commands_from_same_scene"]
            extra='<p>На дополнительно переснятой валидации модель, обученная с пересочетанием, дала '+controlled_ci(q)+' за все входы сверх собственной RGB-версии. На одних полных весах правильная траектория против траектории другой экспозиции того же резкого кадра дала '+controlled_ci(path)+', правильные прямые команды — '+controlled_ci(cmd)+'. Это искусственное изменение движения в '+q["frames"]+' сильных кадрах, шесть семейств образуют три независимые пары, по которым посчитан ДИ.</p>'
    sheet("Помогает ли показать одну резкую сцену с двумя разными смазами?",
          '<p>DeepBlind с двумя решениями обратной задачи, 1200 шагов, один старт. Для '+str(info["verified_sharp"])+' учебных экспозиций из 12 семейств смена движения сохранила тот же резкий эталон. Деблюрер получил картинку и соответствующие движению траекторию по датчикам, команды и измерения. В таблице — обычные кадры.</p>'+imgs+
          '<p>Ячейки показывают изменение выигрыша от входа в процентных пунктах с парным 95%-м ДИ.</p>'+
          tab(["Вклад в снижение MSE","Прежняя валидация, 87 сильных кадров","Валидация манёвров, 1155 сильных кадров"],values)+
          '<p>На манёврах полная версия давала сверх своей RGB-версии '+num(float(r["native_gain"]),3)+'% при обычном обучении, после пересочетания — '+num(float(r["crossed_gain"]),3)+'%. Каждая выборка включает шесть валидационных семейств.</p>'+extra)

def verify_transfer_numbers():
    """The visual/optical diagnostics use the same frozen RGB and trajectory experts."""
    optical=HERE/"optical-transfer/validation.csv"
    reference=HERE/"local-confidence/historical/gains.csv"
    if not optical.exists() or not reference.exists():return
    total=next(r for r in rows(optical) if r["band"]=="all")
    comparison=next(r for r in rows(reference) if r["base"]=="rgb_expert" and r["mode"]=="path_expert")
    for x,y in (("rgb_mse_contribution","mse_ref"),("path_mse_contribution","mse_new")):
        if abs(float(total[x])-float(comparison[y]))>1e-8:raise ValueError("Mismatching full-image MSE for the frequency decomposition")

def paired_training_section(sheet,tab,num):
    regimes=(("matched-exposures","Обычная ошибка резкого кадра"),
             ("consistent-exposures","Дополнительно сближать два восстановления"),
             ("self-shutter","Дополнительно воспроизводить свой смаз"),
             ("cross-shutter","Дополнительно воспроизводить смаз второй экспозиции"))
    table=[]
    for folder,label in regimes:
        path=HERE/folder/"validation-gains.csv"
        if not path.is_file():continue
        vs={(r["base"],r["arm"]):r for r in rows(path) if r["split"]=="maneuvers"}
        def effect(a,b):
            r=vs[a,b]
            return num(float(r["gain"]),3)+"% ["+num(float(r["low"]),3)+"; "+num(float(r["high"]),3)+"]"
        r=vs["rgb","full"]
        table.append([label,num(float(r["mse_base"]),3),num(float(r["mse_new"]),3),
                      effect("rgb","full"),effect("path_sensors","full")])
    if len(table)<2:return
    sheet("Как учить на двух смазах одного резкого кадра?",
          "<p>DeepBlind с двумя решениями обратной задачи. Каждая строка использует те же пары кадров, те же веса в начале и 1200 шагов. В паре обе экспозиции имеют один резкий эталон. На обычной валидации с манёврами модель обрабатывает один кадр за раз. Все траектории на входе предсказаны только по датчикам. 1155 сильных кадров, шесть семейств, один старт обучения.</p>"+
          tab(["Функция потерь при обучении","MSE, картинка","MSE, картинка + траектория камеры + команды + датчики","Все входы сверх картинки, снижение MSE [95% ДИ]","Команды сверх картинки + траектории + датчиков [95% ДИ]"],table)+
          "<p>Наименьшая MSE полной системы среди завершённых режимов — "+min(table,key=lambda r:float(r[2].replace(",",".")))[2]+". Столбец справа измеряет вклад прямых команд в каждом режиме. Покадровые оценки и веса сохранены для всех пяти наборов входов.</p>")

def paired_component_section(sheet,tab,num):
    root=HERE/"paired-errors"
    if not (root/"effects.csv").is_file():return
    vals={(r["group"],r["arm"]):r for r in rows(root/"metrics.csv")}
    recs={(r["group"],r["base"],r["arm"],r["component"]):r for r in rows(root/"effects.csv")}
    p=vals["selected_strong","full"];strong=vals["both_strong","full"]
    show=[]
    for a,b,tag in (("rgb","path","Траектория сверх картинки"),("path","path_commands","Команды сверх картинки и траектории"),
                    ("path_commands","full","Датчики сверх картинки, траектории и команд"),
                    ("path_sensors","full","Команды сверх картинки, траектории и датчиков"),
                    ("rgb","full","Все входы сверх картинки")):
        row=[tag]
        for k in ("average_mse","common_mse","difference_mse"):
            r=recs["selected_strong",a,b,k]
            row.append(num(float(r["reduction"]),3)+" ["+num(float(r["low"]),3)+"; "+num(float(r["high"]),3)+"]")
        show.append(row)
    sheet("Какая часть ошибки меняется при другом смазе одной сцены?",
          "<p>DeepBlind с двумя решениями обратной задачи, 4800 шагов, один старт. Два разных движения камеры снимают один резкий эталон. Каждый из двух запусков модели получает одну картинку и показания своего движения. На "+p["frames"]+" парах экспозиций одно из движений всегда сильное. Сначала измеряем среднюю MSE двух кадров. Затем раскладываем её на ошибку полусуммы восстановлений относительно эталона и энергию полуразности. Все значения таблицы — снижение в единицах MSE. Положительное число означает улучшение. ДИ рассчитаны по трём независимым парам семейств.</p>"+
          tab(["Изменение входа деблюрера","Вся MSE пары ↓ [95% ДИ]","Общая часть ↓ [95% ДИ]","Различающаяся часть ↓ [95% ДИ]"],show)+
          "<p>У полной модели на общую часть пришлось "+num(float(p["common_pct"]),1)+"% средней MSE двух кадров. Когда оба движения сильные, доля составляет "+num(float(strong["common_pct"]),1)+"% на "+strong["frames"]+" парах экспозиций. В обе величины входят эффекты изображения и смаза. В паре использован один seed шума сенсора.</p>")

def innovation_section(sheet,tab,num,display):
    groups=("body","joints","plan")
    names=("Скорость корпуса","Заданные углы суставов","Поворот в доставленном плане")
    root=HERE/"command-innovation"
    complete=[(n,root/f"prospective-{n}-gains.csv") for n in (1,2,3) if (root/f"prospective-{n}-gains.csv").is_file()]
    supplement=HERE/"innovation-maneuvers/source-gains.csv"
    if supplement.is_file():complete.append(("2, целевые манёвры",supplement))
    if not complete:return
    out=[]
    for n,path in complete:
        metrics={(r["source"],r["contrast"]):r for r in rows(path)}
        for sig,tag in zip(groups,names):
            a=metrics[sig,"all_direct_commands"];b=metrics.get((sig,"this_direct_source"))
            def interval(r):
                if not r or not r["gain"]:return "—"
                return num(float(r["gain"]),3)+"%"+(" ["+num(float(r["bonf_low"]),3)+"; "+num(float(r["bonf_high"]),3)+"]" if r["bonf_low"] else "")
            out.append([str(n)+" · "+display(a["architecture"]),tag,a["frames"]+" / "+a["eligible_strong"],a["families"],interval(a),interval(b)])
    latest=complete[-1][1]
    direct=[r for r in rows(latest) if r["source"]=="plan" and r["contrast"]=="this_direct_source"]
    extra=""
    if direct:
        r=direct[0]
        if r["gain"] and r["low"]:
            extra="<p>В последнем показанном наборе из "+r["eligible_strong"]+" сильных кадров с полученным планом его значение было необычным в "+r["frames"]+". В этой группе включение только правильного прямого входа плана на тех же весах дало "+num(float(r["gain"]),3)+"% [95% ДИ "+num(float(r["low"]),3)+"; "+num(float(r["high"]),3)+"].</p>"
    sheet("Помогают ли команды в кадрах, где датчики плохо предсказывают их значение?",
          "<p>Для скорости корпуса, целевых углов суставов и принятого плана независимо предсказано их последнее значение по доступным датчикам и траектории. Включены все сильные кадры с ошибкой выше или на 90-м процентиле обучения. Для порогов регрессия не видела семейство оцениваемого тренировочного кадра. Выход деблюрера — полный резкий RGB. По три старта весов. Первая серия исследовательская, для следующих серий правила зафиксированы заранее.</p>"+
          tab(["Серия и надстройка DeepBlind","Какую команду было трудно предсказать","Отобрано / сильных кадров с этой командой","Семейств","Все прямые команды сверх картинки + траектории + датчиков","Только данный источник включён дополнительно при фиксированных полных весах"],out)+
          "<p>В предпоследнем столбце варианты переобучены на одинаковых кадрах. В последнем полная модель сохраняет все остальные прямые команды и одну и ту же траекторию по датчикам. Показано относительное снижение MSE. Индивидуальные интервалы 98,33% дают поправку Бонферрони на три группы внутри каждого сравнения. Группы могут пересекаться. В CSV сохранены и отдельные 95%-е интервалы.</p>"+extra)
