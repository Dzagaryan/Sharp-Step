"""Questions resolved by geometry, training-budget and identical-RGB diagnostic controls."""
import csv
from study_data import HERE

def rows(path):
    with path.open() as f:return list(csv.DictReader(f))

def geometry_section(sheet,tab,ci,num):
    result=[]
    for budget in (1200,4800):
        path=HERE/"geometry-and-inputs"/str(budget)/"comparisons.csv"
        if not path.is_file():continue
        entries={(r["split"],r["contrast"],r["base_arm"],r["arm"]):r for r in rows(path)}
        for split,name in (("historical","Прежняя валидация"),("maneuvers","Валидация манёвров")):
            def entry(contrast,base="full",arm="full"):
                r=entries.get((split,contrast,base,arm))
                return ci(r) if r else "Обучение идёт"
            r=entries[split,"true_swap_fixed_predicted","full","full"]
            result.append([name+" · "+r["frames"]+" кадров",budget,entry("true_swap_fixed_predicted"),
                           entry("true_retrained"),entry("signal_true","path_sensors")])
    if not result:return
    direction=""
    path=HERE/'path-direction/effects.csv'
    if path.is_file() and (HERE/'path-direction/coverage.json').is_file():
        import json
        counts=json.loads((HERE/'path-direction/coverage.json').read_text())
        data={(r['before'],r['after']):r for r in rows(path) if r['group']=='strong'}
        geom=data['sensors_ordered','commands_ordered']
        image=data['full_sensors_native','full_commands_native']
        direction=('<p>На тех же 1155 сильных кадрах включение команд только в предсказателе изменило '
                   'среднеквадратичное расстояние до истинного следа с '+num(float(geom['mse_base'])**.5,3)+
                   ' до '+num(float(geom['mse_new'])**.5,3)+' пикселя. Для прогноза по одним датчикам '
                   'обратное направление было ближе к истинной траектории на '+str(counts['reverse_is_closer']['sensors'])+
                   ' кадрах. У полной модели с фиксированными весами (1200 шагов) включение команд в предсказателе '
                   'дало снижение MSE готового RGB '+ci(image)+'. Прямые команды деблюрер получал в обоих опытах.</p>')
    sheet("Сколько даёт точное движение камеры при тех же прямых входах?",
          "<p>DeepBlind с двумя решениями обратной задачи восстанавливает полный RGB по картинке + траектории камеры + командам + сырым датчикам. Сначала меняется лишь источник пяти поз во время восстановления. Затем сравниваются две заново обученные системы, каждая получает свой источник и при обучении, и при восстановлении. В последнем столбце обе системы получают одинаковую истинную траекторию. Все числа — снижение MSE, парный 95%-й интервал по шести семействам каждой валидации. Один старт весов.</p>"+
          tab(["Выборка сильного движения","Шаги","Истинные позы вместо прогнозных, веса фиксированы","Обучение и оценка с истинными позами сверх обучения и оценки с прогнозом","Команды сверх картинки + истинной траектории + датчиков"],result)+
          "<p>На манёврах подстановка истинных поз в уже обученную полную модель дала "+result[1][2]+" при 1200 шагах. Источник истинных поз — симулятор. Доверительный интервал относится к различиям между семействами при одном старте обучения.</p>"+direction)

def budget_section(sheet,tab,ci,num):
    reports=[]
    for scope,title in (("historical","Валидация"),("prospective-3","Независимый тест серии 3")):
        path=HERE/"matched-budgets"/(scope+"-interaction.csv")
        if path.is_file():reports.append((title,rows(path)))
    if not reports:return
    table=[]
    for name,records in reports:
        for r in records:
            a,b=r["base"],r["arm"]
            effect={("rgb","full"):"Все входы сверх картинки",("rgb","path"):"Траектория сверх картинки",("path","path_commands"):"Команды сверх картинки и траектории",
                    ("path_commands","full"):"Датчики сверх картинки, траектории и команд",("path_sensors","full"):"Команды сверх картинки, траектории и датчиков"}[a,b]
            def fmt(k):return num(float(r[k]),3)
            table.append([name+" · "+r["families"]+" сем.",effect,fmt("short_gain")+"%",fmt("long_gain")+"%",
                          fmt("difference_pp")+" ["+fmt("low")+"; "+fmt("high")+"]"])
    sheet("Увеличивает ли более долгое обучение вклад каждого прямого входа?",
          "<p>Одна надстройка DeepBlind с двумя решениями обратной задачи, три старта. Равный бюджет всех пяти вариантов внутри каждого расписания. Выбор режима применения основан на RGB-валидации. В последнем столбце парный интервал учитывает четыре модели и общие семейства.</p>"+
          tab(["Выборка","Какой вход добавлен деблюреру","1200 шагов, снижение MSE","4800 шагов, снижение MSE","Изменение вклада, процентные пункты [95% ДИ]"],table)+
          "<p>Положительная разница означает, что при 4800 шагах данный вход сильнее снизил MSE изображения. В matched-budgets/ отдельно приведена и абсолютная MSE каждого варианта при обоих расписаниях.</p>")

def patch_section(sheet,tab,ci,num):
    root=HERE/"internal-patches"
    if not (root/"intervention-gains.csv").is_file():return
    tested=[r for r in rows(root/"intervention-gains.csv") if r["split"]=="maneuvers"]
    labels={"same_scale":"Поиск только в одном масштабе","no_optical_weight":"Одинаковое доверие к участкам при разных движениях","no_transfer":"Перенос деталей из других участков выключен","foreign_history":"Команды и датчики взяты у другого семейства при сходной силе движения"}
    table=[[labels[r["condition"]],num(float(r["mse_base"]),3),num(float(r["mse_new"]),3),ci(r)] for r in tested]
    full=next(r for r in rows(root/"validation-gains.csv") if (r["split"],r["base"],r["arm"])==("maneuvers","rgb","full"))
    sheet("Восстанавливает ли сеть детали по другим участкам того же кадра?",
          "<p>DeepBlind ищет похожие области в двух масштабах и учитывает ожидаемую сохранность пространственных частот по траектории и телеметрии. Полный вход — картинка + траектория камеры по датчикам + команды + датчики. Выход — полный резкий RGB. Ниже меняется только указанный механизм при одних и тех же полных весах. Валидация манёвров, 1155 сильных кадров, шесть семейств, один старт.</p>"+
          tab(["Вмешательство","MSE после вмешательства","MSE при штатном восстановлении","Снижение MSE при возврате штатного режима [95% ДИ]"],table)+
          "<p>При раздельном обучении выигрыш полной системы сверх её RGB-версии на этих кадрах составил "+ci(full)+".</p>")

def ambiguity_section(sheet,tab,ci,num):
    root=HERE/"ambiguous-exposures"
    res=[]
    for regime,caption in (("calibration","Обычные кадры"),("ambiguous-exposures","Обычные кадры и пары с одинаковым входным RGB")):
        path=root/(regime+"-pair-summary.csv")
        if not path.is_file():continue
        records={(r["arm"],r["mode"],r["triple"]):r for r in rows(path)}
        for arm,caption2 in (("rgb","Картинка"),("path","Картинка + траектория камеры"),("full","Картинка + траектория камеры + команды + датчики")):
            r=records[arm,"correct","all"]
            res.append([caption,caption2,num(float(r["mse"]),2),num(float(r["contrast_recovered_pct"]),1)+"%",
                        " / ".join(num(float(records[arm,"correct",g]["contrast_recovered_pct"]),1)+"%" for g in ("0","1"))])
    if not res:return
    extra=""
    if (root/"validation-gains.csv").is_file():
        records=[r for r in rows(root/"validation-gains.csv") if r["split"]=="maneuvers"]
        def pick(training,a,b):return next(r for r in records if (r["training_base"],r["base"],r["arm"])==(training,a,b))
        both=pick("ambiguity","rgb","full");training=pick("natural","full","full");command=pick("ambiguity","path_sensors","full")
        extra="<p>На 1155 обычных сильных кадрах шести валидационных семейств на ровной опоре обучение с парами дало снижение MSE полной системы относительно обычного обучения "+ci(training)+". Внутри нового обучения картинка + траектория камеры + команды + датчики сверх картинки дали "+ci(both)+", команды сверх картинки + траектории + датчиков дали "+ci(command)+".</p>"
    centered=HERE/"paired-contrast/validation-gains.csv"
    if centered.is_file():
        checked={(r["old"],r["new"],r["base"],r["arm"]):r for r in rows(centered) if r["split"]=="maneuvers"}
        only=checked["natural","contrast","full","full"]
        absolute=checked["absolute","contrast","full","full"]
        random=checked["random_sign","contrast","full","full"]
        extra+="<p>Во второй проверке сохранены все 1200 обычных мини-пакетов. Полная модель обучалась дополнительно различать два эталона по поступившим сигналам. На обычных кадрах снижение MSE относительно исходного обучения составило "+ci(only)+", относительно обучения по двум абсолютным эталонам "+ci(absolute)+", относительно обучения со случайной перестановкой эталонов "+ci(random)+".</p>"
    linear=root/"linear-summary.csv"
    if linear.is_file():
        lin={r["method"]:r for r in rows(linear) if r["triple"]=="all" and r["assignment"]=="correct"}
        learned=next(r for r in res if r[0]=="Обычные кадры" and r[1].endswith("датчики"))
        extra+="<p>Для сравнения обычный обратный фильтр с регуляризацией, подобранной на 256 учебных парах, дал MSE "+num(float(lin["predicted"]["mse"]),2)+" при предсказанном ядре и "+num(float(lin["true"]["mse"]),2)+" при точном ядре. Полная нейросеть, обученная на обычных кадрах, дала MSE "+learned[2]+".</p>"
    sheet("Умеет ли DeepBlind выбрать разное восстановление для одной картинки?",
          "<p>600 искусственных пар из двух непересекающихся троек валидационных семейств. Для каждой пары один и тот же фрагмент RGB и два разных эталона образованы перестановкой двух ядер смаза. Только траектория, команды и показания приборов различают наблюдения для сети. Эталоны этих пар сами содержат заданный синтетический смаз. Сравнение на обычных кадрах использует исходный резкий эталон.</p>"+
          tab(["Данные обучения","Входы DeepBlind","MSE на искусственных парах","Восстановлено энергии разности эталонов","По двум независимым тройкам"],res)+
          "<p>Результат 0% соответствует одинаковому восстановлению для обоих случаев, 100% — точной разности двух эталонов. Ошибка их общего среднего в этот процент не входит. На этих парах равный ответ даже при точно известном среднем оставляет 8,29 единицы MSE. Показаны результаты по обеим тройкам отдельно. Статистика по подменам отдельных входов хранится в ambiguous-exposures/diagnostic/.</p>"+extra)

def sampling_section(sheet,tab,ci,num):
    root=HERE/"exposure-sampling"
    if not (root/"coverage.json").is_file():return
    values={r["method"]:r for r in rows(root/"metrics.csv") if r["group"]=="strong"}
    effects={(r["base"],r["method"]):r for r in rows(root/"gains.csv") if r["group"]=="strong"}
    data=[]
    for base,new,name in (("true5","true_clock","Пять истинных поз камеры"),("sensor5","sensor_clock","Пять поз по датчикам"),
                          ("command5","command_clock","Пять поз по датчикам и командам")):
        x,y=values[base],values[new]
        data.append([name,num(float(x["render_mse"]),4),num(float(y["render_mse"]),4),
                     num(float(x["projected_rms_px"]),4)+" / "+num(float(y["projected_rms_px"]),4),ci(effects[base,new])])
    aperture=HERE/"pixel-aperture"
    details=""
    if (aperture/"optics.csv").is_file():
        by={r["quantity"]:r for r in rows(aperture/"optics.csv")}
        details="<p>Проверено и пространственное усреднение внутри пикселя. На тех же 1155 сильных кадрах переход от центрального луча к четырём лучам на пиксель дал MSE между резкими эталонами "+num(float(by["target_difference"]["mse"]),2)+". Между чистыми смазанными кадрами MSE составила "+num(float(by["clean_exposure_difference"]["mse"]),2)+". Это различие двух способов съёмки одной сцены. Главный тест использует прежний эталон.</p>"
    if (aperture/"interactions.csv").is_file():
        by={(r["camera"],r["target"],r["base"],r["arm"]):r for r in rows(aperture/"gains.csv")}
        pt=by["point","point","rgb","full"];area=by["area","area","rgb","full"]
        details+="<p>Два решения обратной задачи, 4800 шагов. Картинка + траектория камеры + команды + сырые датчики против картинки. На исходной камере выигрыш "+ci(pt)+", при усреднении четырёх лучей и во входе, и в эталоне "+ci(area)+". Рабочие пакеты и веса каждой модели одинаковы в обоих опытах.</p>"
    source_audit=HERE/'camera-input-audit/summary.json'
    if source_audit.is_file():
        import json
        replay=json.loads(source_audit.read_text())
        details+="<p>Проверили, через что телеметрия влияет на синтетическое изображение. При сохранении истинного движения камеры, сцены и шума заменили "+str(replay['replaced_robot_arrays'])+" массивов записи робота и план пакетами другого семейства. Все "+str(replay['frames'])+" смазанных кадров и все резкие эталоны совпали побайтово с исходными. При остановке камеры внутри выдержки изменились все "+str(replay['exposures_changed_by_static_control'])+" смазанных кадров. В этой симуляции команды и датчики могут помочь восстановлению через сведения о движении, которое рабочая система знает лишь приближённо.</p>"
    sheet("Какая ошибка возникает между пятью точками экспозиции?",
          "<p>Одна и та же сцена и центральная поза пересняты по 48 моментам выдержки. За эталон взята экспозиция по полной траектории симулятора. Сравниваются два способа интерполяции пяти поз — по узлам камеры и с учётом времени измерений 200 Гц. Проверено точное воспроизведение всех 1800 записанных шумных кадров. Таблица охватывает 1155 сильных кадров шести семейств валидации. Меньшая ошибка означает более точное предсказание наблюдаемого смаза.</p>"+
          tab(["Источник траектории","MSE смазанного RGB, обычная интерполяция","MSE смазанного RGB, с учётом времени отсчётов","RMS проекции в пикселях, обычная / по отсчётам","Снижение ошибки рендера [95% ДИ]"],data)+
          "<p>При обычной интерполяции добавление команд в предсказатель изменило ошибку рендера на "+ci(effects["sensor5","command5"])+". Сама подстановка истинных пяти поз снизила её на "+ci(effects["sensor5","true5"])+". Эти проценты характеризуют воспроизведение исходного смаза. Выигрыш в восстановлении резкого кадра измерен в отдельном опыте с истинными позами.</p>"+details)

def distance_section(sheet,tab,ci,num):
    root=HERE/"near-surface"
    if not (root/"gains.csv").is_file():return
    groups={r["group"]:r for r in rows(root/"gains.csv") if (r["base"],r["arm"])==("rgb","full")}
    cover={(r["split"],r["group"]):r for r in rows(root/"coverage.csv")}
    names=(("all","Все сильные кадры"),("at_least_25cm","От 25 см"),("under_25cm","Ближе 25 см"),("under_5cm","Из них ближе 5 см"))
    records=[]
    for group,name in names:
        r=groups[group]
        records.append([name,cover["train",group]["frames"],r["frames"]+" / "+r["families"],num(float(r["mse_base"]),2),
                        num(float(r["mse_new"]),2),num(float(r["rgb_total_mse_pct"]),2)+"%"])
    extra=""
    native=root/"cohorts/coverage.csv"
    if native.is_file():
        by={(r["cohort"],r["group"]):r for r in rows(native)}
        parts=[]
        for k,name in (("train","исходное обучение"),("validation","историческая валидация"),("prospective-1","первый независимый набор"),("prospective-2","второй независимый набор"),("prospective-3","третий независимый набор")):
            if (k,"all") in by:
                row=by[k,"under_25cm"]
                parts.append(name+" — "+row["frames"]+" из "+by[k,"all"]["frames"]+" сильных кадров")
        extra+="<p>Проверка распространённости медианной глубины меньше 25 см по другим наборам. "+", ".join(parts)+".</p>"
    first=root/"cohorts/prospective-1-gains.csv"
    if first.is_file():
        group=next(r for r in rows(first) if r["group"]=="under_5cm" and r["base_model"]!=r["model"] and r["base"]=="rgb" and r["arm"]=="full")
        extra+="<p>В первом независимом наборе на "+group["frames"]+" кадрах одного семейства ближе 5 см средняя MSE оказалась "+num(float(group["mse_base"]),2)+" для лучшей RGB-модели первой серии и "+num(float(group["mse_new"]),2)+" для полной частотной надстройки. Одна только близость поверхности не объясняет величину ошибки на новых маршрутах.</p>"
    limit=root/"cohorts/prospective-1-close-only-limit.csv"
    if limit.is_file():
        bound=next(r for r in rows(limit) if r["group"]=="under_25cm")
        extra+="<p>Даже идеальное восстановление всех "+bound["frames"]+" кадров ближе 25 см первого независимого теста при сохранении прежней ошибки на остальных снизило бы общую MSE RGB максимум на "+num(float(bound["share_pct"]),2)+"%. Для целевых 30% понадобилось бы снизить MSE оставшихся кадров ещё на "+num(float(bound["required_gain_other_frames_pct"]),2)+"%.</p>"
    training_note=""
    coverage=HERE/"near-walls/coverage.csv"
    if coverage.is_file():
        by={(r["split"],r["group"]):r for r in rows(coverage)}
        tr=by["train","under_0.25"];va=by["development_validation","under_0.25"]
        training_note+="<p>Для нового диагностического опыта в оптической сцене помещена близкая стена. Обе ветви одного маршрута видят общую неподвижную стену. После пересъёмки расстояние до середины видимой сцены меньше 25 см на "+tr["frames"]+" сильных учебных кадрах из "+tr["families"]+" семейств и на "+va["frames"]+" проверочных из "+va["families"]+". Движение и телеметрия воспроизведены из прежних записей Go2. Стена виртуальная.</p>"
    measured=HERE/"near-walls/validation-gains.csv"
    if measured.is_file():
        by={(r["camera"],r["group"],r["old"],r["new"],r["base"],r["arm"]):r for r in rows(measured)}
        a=by["native","all","limited","wide","full","full"];b=by["close","all","limited","wide","full","full"]
        training_note+="<p>Расширение глубины при одинаковых весах инициализации и прямых входах после отдельного обучения изменило MSE полного кадра на "+ci(a)+" в исходных сценах и "+ci(b)+" с близкой виртуальной стеной.</p>"
    sheet("Сколько ошибки приходится на кадры с поверхностью вплотную к камере?",
          "<p>Два решения обратной задачи внутри DeepBlind, 4800 шагов, один старт. Результат — целый RGB-кадр. Полный прямой вход — картинка + траектория камеры по датчикам + команды + сырые датчики. Строки выделены по медианной истинной глубине видимых точек. Последний столбец учитывает исходный равный вес шести семейств.</p>"+
          tab(["Медианная глубина","Сильные кадры в дополнительных учебных маршрутах","Кадры / семейства валидации","MSE только картинка","MSE полный вход","Доля суммарной MSE модели по картинке"],records)+
          "<p>Все естественные случаи ближе 25 см пришлись на один маршрут. На девять кадров ближе 5 см приходится "+num(float(groups["under_5cm"]["rgb_total_mse_pct"]),2)+"% общей ошибки RGB. В прежней ветви оценки глубины минимум составлял 25 см. Ограничение истинной глубины этим диапазоном даёт RMS ошибки следа "+num(float(cover["development_validation","under_5cm"]["depth_clip_rms_px"]),2)+" пикселя на этих девяти кадрах. Это ретроспективная диагностика. Все кадры входят в основную строку.</p>"+extra)

    example=root/"example.png"
    if example.is_file():
        sheet("Как выглядит восстановление в кадре с минимальной глубиной?",
              '<p>Кадр выбран по минимальной медианной глубине среди всех 1155 сильных валидационных кадров. В каждой ячейке один и тот же участок. Пять вариантов DeepBlind с двумя решениями обратной задачи обучались по 4800 шагов.</p>'+
              '<img style="display:block;width:94%;max-height:392px;object-fit:contain;object-position:left" src="'+example.as_uri()+'">'+training_note)

def ground_section(sheet,tab,ci,num):
    geometry = HERE/"ground-plane"
    learned = HERE/"ground-optics"
    arms = (("rgb","Картинка"), ("path","Картинка + траектория камеры"),
            ("path_commands","Картинка + траектория камеры + команды"),
            ("path_sensors","Картинка + траектория камеры + датчики"),
            ("full","Картинка + траектория камеры + команды + датчики"))
    if not (geometry/"inverse-depth-gains.csv").is_file():return
    values = {r["arm"]:r for r in rows(geometry/"validation-geometry.csv") if r["group"]=="strong"}
    effects = {(r["base"],r["arm"]):r for r in rows(geometry/"inverse-depth-gains.csv") if r["group"]=="strong"}
    fixed = geometry/"restoration-gains.csv"
    frozen = {(r["base"],r["arm"]):r for r in rows(fixed) if r["regime"]=="fixed"} if fixed.is_file() else {}
    def metric(r,k):
        return num(float(r[k]),3)
    table = [[name,metric(values[t],"inverse_depth_rms")] for t,name in arms]
    full = values["full"]
    intro = ("<p>По доставленным данным Go2 линейная модель оценивает высоту и наклон камеры относительно пола сцены. "
             "К датчикам относятся IMU, суставы, силы контакта и положения стоп. Траектория во всех строках предсказана по датчикам. "
             "Обучение на 12 семействах. На валидации пол виден в "+full["frames_with_floor"]+" из "+full["frames"]+
             " сильных кадров и занимает в среднем по кадрам "+num(float(full["visible_area_pct"]),1)+"% изображения.</p>")
    interpretation = ("<p>Команды сверх картинки + траектории камеры + датчиков снизили квадрат ошибки обратной глубины на "+
                      ci(effects["path_sensors","full"])+". Сырые датчики сверх картинки + траектории камеры + команд дали "+
                      ci(effects["path_commands","full"])+".</p>")
    if (geometry/"balanced/gains.csv").is_file():
        balanced = {(r["base"],r["arm"]):r for r in rows(geometry/"balanced/gains.csv") if r["group"]=="all"}
        interpretation += ("<p>При перекрёстной проверке на 18 семействах с тремя типами рельефа снижение квадрата ошибки "
                           "обратной глубины составило "+metric(balanced["rgb","full"],"gain")+"% для всех входов сверх картинки и "+
                           metric(balanced["path_sensors","full"],"gain")+"% для команд сверх датчиков и траектории. "
                           "Каждое семейство оценено вне своей учебной части.</p>")
    if frozen:
        interpretation += ("<p>У фиксированного двухшагового DeepBlind замена обычной плоскости смаза на оценённую по всем входам "
                           "снизила MSE готового RGB с "+metric(frozen["path_standard","full"],"mse_base")+" до "+
                           metric(frozen["path_standard","full"],"mse_new")+", выигрыш "+ci(frozen["path_standard","full"])+
                           ". В этом же опыте добавление команд поверх траектории и датчиков дало "+ci(frozen["path_sensors","full"])+".</p>")
    budget=HERE/"ground-regions/fixed-error-budget.csv"
    if budget.is_file():
        r=next(r for r in rows(budget) if (r["baseline"],r["region"])==("rgb","floor"))
        interpretation+=("<p>Если в исходном RGB-деблюрере идеально восстановить каждый пиксель видимого пола, сохранив остальные, "
                         "то на этих же кадрах MSE снизится максимум на "+num(float(r["upper_bound_gain_percent"]),2)+
                         "% — с "+metric(r,"full_mse")+" до "+metric(r,"mse_if_perfect_in_region")+
                         ". На остальную сцену приходится "+num(100-float(r["upper_bound_gain_percent"]),2)+"% ошибки.</p>")
    sources = ('<p>Методы восстановления с учётом глубины — '
               '<a href="https://arxiv.org/pdf/1903.00231">Pan, Dai и Liu, WACV 2019</a> · '
               '<a href="https://openaccess.thecvf.com/content_cvpr_2013/papers/Paramanand_Non-uniform_Motion_Deblurring_2013_CVPR_paper.pdf">Paramanand и Rajagopalan, CVPR 2013</a>.</p>')
    sheet("Насколько точно данные Go2 позволяют оценить расстояние до пола?",intro+
          tab(["Что получает модель геометрии","RMS ошибки обратной глубины видимого пола, м⁻¹ ↓"],table)+interpretation+sources)
    if not (learned/"validation-gains.csv").is_file():return
    pairs = {(r["base"],r["arm"]):r for r in rows(learned/"validation-gains.csv") if r["split"]=="maneuvers"}
    models = {r["arm"]:r for r in rows(learned/"architecture-gains.csv") if r["split"]=="maneuvers"}
    interventions = {r["condition"]:r for r in rows(learned/"intervention-gains.csv")}
    table = [[name,metric(models[t],"mse_base"),metric(models[t],"mse_new"),ci(models[t])] for t,name in arms]
    intro = ("<p>Выход обеих моделей — целый резкий RGB. Вторая надстройка учится различать пол и остальную сцену и "
             "восстанавливать пиксели с учётом разной глубины. Обе обучены 1200 шагов на одинаковых кадрах, один старт. "
             "Вторая также получает разметку видимого пола при обучении. Траектория по датчикам одинакова у обеих. "
             "1155 сильных кадров, парные интервалы по шести семействам.</p>")
    conclusion = ("<p>Внутри надстройки с геометрией пола одна траектория сверх картинки дала "+ci(pairs["rgb","path"])+
                  ". Команды сверх картинки + траектории дали "+ci(pairs["path","path_commands"])+
                  ", сырые датчики поверх этих трёх входов — "+ci(pairs["path_commands","full"])+
                  ". При уже включённых датчиках и траектории команды дали "+ci(pairs["path_sensors","full"])+".</p>")
    conclusion += ("<p>Полная модель превзошла собственную RGB-версию на "+ci(pairs["rgb","full"])+
                   ". При фиксированных весах включение оператора смаза по полу изменило MSE на "+ci(interventions["without_floor"])+
                   ". Выигрыш обученной архитектуры при полном входе нельзя целиком приписать этому оператору.</p>")
    regional = HERE/"ground-regions/contributions.csv"
    if regional.is_file():
        parts = {(r["base"],r["new"],r["region"]):r for r in rows(regional)}
        v=parts["strong_rgb","full","floor"]
        other=parts["strong_rgb","full","elsewhere"]
        conclusion += ("<p>У сильнейшего выбранного RGB-деблюрера (4800 шагов, восстановление по участкам) MSE "+
                       metric(v,"mse_base")+", у полной модели с геометрией пола "+metric(v,"mse_new")+
                       ". Снижение MSE "+metric(v,"whole_gain")+"% ["+metric(v,"whole_low")+"; "+metric(v,"whole_high")+
                       "]. Вклад пикселей видимого пола "+metric(v,"contribution_pp")+" п. п., остальной сцены "+
                       metric(other,"contribution_pp")+" п. п.</p>")
        c=parts["path_sensors","full","floor"]
        tr=parts["rgb","path","floor"]
        conclusion+=("<p>Если в одной полной сети отключить все дополнительные входы, MSE поднимается до "+
                     metric(tr,"mse_base")+". Возврат одной траектории снижает её на "+metric(tr,"whole_gain")+
                     "% ["+metric(tr,"whole_low")+"; "+metric(tr,"whole_high")+"]. В этой же сети включение команд сверх траектории и датчиков дало "+
                     metric(c,"whole_gain")+"% ["+metric(c,"whole_low")+"; "+metric(c,"whole_high")+"].</p>")
    else:
        subset = geometry/"parallax-gains.csv"
        if subset.is_file():
            cases = [r for r in rows(subset) if (r["model"],r["base"],r["arm"])==("ground_trainable","rgb","full")]
            if cases:conclusion += ("<p>На "+cases[0]["frames"]+" кадре с выраженным параллаксом пола (порог 0,2023 пикселя по обучению) "
                                    "полный вход дал "+ci(cases[0])+" относительно картинки той же модели.</p>")
    sheet("Улучшает ли обучаемая геометрия пола восстановление RGB?",intro+
          tab(["Что получает деблюрер","MSE, два шага восстановления","MSE, два шага с геометрией пола",
               "Снижение MSE при замене надстройки [95% ДИ]"],table)+conclusion)

def visibility_section(sheet,tab,ci,num):
    root=HERE/"shutter-visibility"
    if not (root/"interaction.csv").is_file():return
    import json
    thresholds=json.loads((root/"thresholds.json").read_text())
    counts={r["group"]:r for r in rows(root/"coverage.csv") if r["split"]=="development_validation"}
    scores={(r["group"],r["base"],r["arm"]):r for r in rows(root/"gains.csv") if r["model_before"]==r["model_after"]=="ground-optics"}
    effects={(r["criterion"],r["base"],r["arm"]):r for r in rows(root/"interaction.csv") if r["model"]=="ground-optics"}
    overall=counts["all"]
    fieldnames=(("high_occluded","Много точек скрылось за предметом"),("other_occluded","Остальные кадры по этому условию"),
                ("high_outside","Много точек вышло за границу изображения"),("other_outside","Остальные кадры по этому условию"))
    table=[]
    for group,name in fieldnames:
        total=scores[group,"rgb","full"];cmd=scores[group,"path_sensors","full"]
        table.append([name,counts[group]["frames"],num(float(total["mse_base"]),2),num(float(total["mse_new"]),2),ci(total),ci(cmd)])
    d=effects["outside","rgb","full"]
    intro=("<p>Восстановление всего кадра, DeepBlind с обучаемой геометрией пола, 1200 шагов, один старт. "
           "Полный вход — картинка + траектория камеры по датчикам + команды + сырые датчики. Из 1155 сильных кадров отобраны "
           "кадры, в которых за выдержку скрылось более "+num(100*thresholds["occluded"],3)+"% точек центрального кадра "
           "или вышло за край более "+num(100*thresholds["outside"],2)+"%. Оба порога установлены на 2376 учебных кадрах "
           "до подсчёта результатов по этим признакам. Каждое разбиение охватывает все шесть валидационных семейств.</p>")
    conclusion=("<p>При большом выходе за край общий выигрыш от входов изменился на "+num(float(d["difference_pp"]),3)+
                " п. п. ["+num(float(d["low"]),3)+"; "+num(float(d["high"]),3)+"] относительно остальных кадров. "
                "Доверительный интервал рассчитан по парным семействам для разности двух выигрышей.</p>")
    conclusion+=("<p>На "+overall["fine_frames"]+" кадрах проверка по 48 положениям камеры вместо пяти дала в среднем "+
                 num(100*float(overall["occluded48"]),3)+"% скрытых точек и "+num(100*float(overall["outside48"]),2)+
                 "% вышедших за край. Геометрия симулятора использована для отбора кадров. "
                 "В модели изображения со слоями видимость меняется в течение выдержки. "
                 '<a href="https://arxiv.org/abs/1611.09572">Ahn и соавторы</a>.</p>')
    outer=HERE/"outer-field/validation-gains.csv"
    if outer.is_file():
        by={(r["group"],r["old"],r["new"],r["base"],r["arm"]):r for r in rows(outer)}
        native=by["all","fixed_edge","free_edge","full","full"];high=by["high_outside","fixed_edge","free_edge","full","full"]
        conclusion+=("<p>При тех же прямых входах совместное восстановление 12 пикселей за границей относительно повторения крайних пикселей "
                     "дало "+ci(native)+" на всех сильных кадрах и "+ci(high)+" на кадрах с большим выходом за край.</p>")
    optical=HERE/"outer-radiance/optical-gains.csv"
    if optical.is_file():
        row=next(r for r in rows(optical) if (r["group"],r["base"],r["new"])==("all","reflect","true_ring"))
        conclusion+=("<p>Откуда приходит свет у края? Если взять точный цвет сцены за кадром вместо зеркального продолжения, "
                     "MSE предсказания смазанной экспозиции по резкой сцене снижается с "+num(float(row["mse_base"]),2)+
                     " до "+num(float(row["mse_new"]),2)+" ("+ci(row)+"). Это прямое моделирование съёмки на тех же 1155 кадрах. "
                     "Качество восстановления резкого RGB проверяется отдельно.</p>")
    restored=HERE/"outer-radiance/restoration-gains.csv"
    if restored.is_file() and (restored.parent/"command-interaction.csv").is_file():
        records=rows(restored)
        pair=next(r for r in records if (r["group"],r["old"],r["new"],r["base"],r["arm"])==("all","reflect","correct","full","full"))
        interaction=next(r for r in rows(restored.parent/"command-interaction.csv") if r["group"]=="all")
        conclusion+=("<p>На фиксированных весах полной модели замена отражения точными внешними пикселями дала "
                     +ci(pair)+" снижения MSE восстановленного RGB. "
                     "Прирост от прямых команд сверх картинки, траектории и датчиков при этой замене изменился на "
                     +num(float(interaction["change_pp"]),3)+" п. п. ["+num(float(interaction["low"]),3)+"; "
                     +num(float(interaction["high"]),3)+"]. Внешние пиксели доступны только в диагностике симулятора.</p>")
    sheet("Помогают ли входы, когда часть сцены скрывается за время выдержки?",intro+
          tab(["Условие движения камеры","Кадры","MSE картинка","MSE полный вход","Все входы сверх картинки [95% ДИ]",
               "Команды сверх картинки + траектории + датчиков [95% ДИ]"],table)+conclusion)

def terrain_section(sheet,tab,ci,num):
    root=HERE/"terrain-comparison"
    values=[]
    labels={"flat":"Ровный","wave":"Волнистый","uneven":"Неровный"}
    for i in (1,2,3):
        path=root/f"prospective-{i}-gains.csv"
        if not path.is_file():continue
        for r in rows(path):
            if r["comparison"]!="full_vs_best_rgb":continue
            values.append([str(i),labels[r["terrain"]],r["frames"],r["families"],num(float(r["mse_ref"]),3),num(float(r["mse_new"]),3),ci(r)])
    if not values:return
    info="<p>Все шесть прежних валидационных семейств дополнительных манёвров соответствуют ровному рельефу. В двенадцати дополнительных учебных семействах по шесть волнистых и неровных. Их видимый пол в рендерере представляет плоскость. По физическому рельефу меняется движение робота. В каждой основной подтверждающей выборке по восемь независимых семейств каждого типа рельефа.</p>"
    sheet("Как меняется выигрыш полного деблюрера с рельефом под ногами?",
          info+"<p>Сильные кадры основного теста. RGB-основа и полная модель выбраны заранее по валидации для каждой серии. Первая серия исследована по рельефу после просмотра общего результата. Для второй и третьей такое разбиение зафиксировано перед открытием теста. Средние и интервалы рассчитаны по семействам каждого типа.</p>"+
          tab(["Серия","Рельеф в симуляции походки","Кадры","Семейства","MSE, сильнейшая картинка","MSE, картинка + траектория камеры по датчикам + команды + датчики","Снижение MSE [95% ДИ]"],values)+
          "<p>В первой серии на неровном рельефе наблюдался выигрыш "+values[2][-1]+". Уровень в 30% в первой серии не достигнут ни в одном из этих условий. Контрасты каждого отдельного входа для каждой надстройки и рельефа сохранены в terrain-comparison/.</p>")
