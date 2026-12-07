"""Report signal-response headroom and the outcomes of genuinely different sharp-image predictions."""
from study_data import HERE
from shutter_visibility import rows
from data import read


def section(sheet,tab,num,ci):
    root=HERE/"signal-location"
    mag=root/"magnitude-historical.csv"
    if not mag.is_file():return
    values=[r for r in rows(mag) if r["condition"]=="no_commands"]
    names={"one__spectrum":"Частотный фильтр по участкам","two__usr":"Два шага обратной задачи, историческое обучение",
           "cal__usr":"Два шага, добавлены учебные манёвры","long__usr":"Два шага, 4800 обновлений",
           "phase__phase":"Четыре субпиксельные фазы","two__prompt":"Пространственные шаблоны"}
    def fmt(r,k,n):return num(float(r[k]),n)
    table=[[names[r["recipe"]],fmt(r,"correction_rms",3),fmt(r,"rms_needed_for_10",3),
            fmt(r,"upper_gain",2)+"% ["+fmt(r,"low",2)+"; "+fmt(r,"high",2)+"]",fmt(r,"alignment_cosine",3)] for r in values]
    intro=("<p>87 сильных исторических валидационных кадров, шесть семейств, один старт. Один и тот же полный DeepBlind получает "
           "картинку + траекторию камеры по датчикам + сырые датчики. Включение прямых команд меняет восстановленный RGB. "
           "Измерена RMS-разность двух изображений в уровнях RGB8. Для каждого деблюрера посчитано, какое снижение MSE возможно, "
           "если всю эту разность направить точно к резкому эталону.</p>")
    conclusion=("<p>Минимальная RMS-поправка для снижения MSE на 10% равна исходной RMS-ошибке, умноженной на 1 − √0,90. "
                "У всех пяти моделей реальная поправка меньше этого минимума. Косинус 1 означает идеальное направление, 0 — отсутствие "
                "средней проекции на нужную поправку. Граница относится к измеренной величине изменения RGB у этих весов.</p>")
    sheet("Достаточно ли сильно команды меняют выход прежних моделей?",intro+tab(
        ["Надстройка DeepBlind","Фактическое изменение RGB, RMS","Минимум для 10%, RMS","Предел при этой величине, 95% ДИ","Косинус с нужной поправкой"],table)+conclusion)
    learned=[]
    for recipe in ("two__prompt","two__usr","one__spectrum"):
        path=root/recipe/"gains.csv"
        if not path.is_file():continue
        obs={(r["reference"],r["prediction"]):r for r in rows(path) if r["condition"]=="no_commands"}
        def percent(row):
            precision=5 if abs(float(row["gain"]))<.001 else 3
            return fmt(row,"gain",precision)+"% ["+fmt(row,"low",precision)+"; "+fmt(row,"high",precision)+"]"
        learned.append([names[recipe],percent(obs["mse_off","mse_on"]),percent(obs["mse_off","full"]),ci(obs["mse_off","oracle_8"]),ci(obs["mse_off","oracle_1"])])
    if learned:
        detail=""
        region_path=root/"two__prompt"/"regions.csv"
        if region_path.is_file():
            obs={r["region"]:r for r in rows(region_path) if r["condition"]=="no_commands"}
            limits={(r["condition"],r["prediction"]):r for r in rows(region_path.with_name("gains.csv")) if r["reference"]=="mse_off"}
            hi,lo=obs["at_least_5"],obs["below_5"]
            detail=("<p>У надстройки «Пространственные шаблоны» контрастные участки (градиент от 5 уровней RGB8 на пиксель) "
                    "занимают "+fmt(hi,"area_percent",1)+"% кадра. При обычном включении команды их вклад в снижение ошибки целого кадра составил "
                    +fmt(hi,"whole_frame_gain_pp",5)+" п. п., вклад остальных пикселей "+fmt(lo,"whole_frame_gain_pp",5)+" п. п. "
                    "Даже зная резкий эталон, выбор между версиями с командой и без неё даёт всего "
                    +fmt(limits["no_commands","oracle_1"],"gain",3)+"%. Для пары с траекторией и без траектории тот же идеальный выбор даёт "
                    +fmt(limits["no_path","oracle_1"],"gain",2)+"%. Здесь ограничение для команд задают сами два предложенных восстановления.</p>")
        sheet("Помогает ли включать команду только на части изображения?",
              "<p>Картинка + траектория камеры по датчикам + сырые датчики имеются у обеих версий. Полный DeepBlind на тех же весах "
              "выдаёт второй вариант с прямой командой. В каждой ячейке — снижение MSE полного RGB-кадра относительно выключенной команды. "
              "Правило выбора обучено на 2376 сильных кадрах 12 семейств и применено без подбора к 1155 сильным кадрам шести других семейств.</p>"+
              tab(["Надстройка DeepBlind","Команда всюду","Обученное правило по участкам","Идеальный выбор на 8×8 по эталону","Идеальный выбор для каждого RGB-пикселя"],learned)+
              "<p>Два последних столбца показывают, сколько можно выиграть выбором из этих двух готовых картинок. "
              "В рабочем правиле решение для пикселя зависит от контраста, близости к краю кадра, различия двух восстановлений и изменения команд.</p>"+detail)
    if (root/"same-crop.json").is_file():
        figure=read(root/"same-crop.json")
        pct=lambda k: num(100*figure["data"][k]["fraction_pixels_changed"],1)+"%"
        sheet("Как меняется один участок при включении каждого входа?",
              "<p>DeepBlind с двумя шагами обратной задачи. Полный вход — картинка + траектория камеры по датчикам + сырые датчики + команды. "
              "На нижних картах показано изменение выходного RGB при включении только указанного входа. Для всех карт использованы одни веса и одна шкала.</p>"+
              '<img alt="Один и тот же фрагмент и три карты изменений" style="display:block;width:74%;max-height:405px;object-fit:contain;margin:auto" src="signal-location/same-crop.png">'+
              "<p>Центральный участок первого сильного кадра маршрута "+figure["route"]+", кадр "+str(figure["frame"])+". "
              "На этом участке включение траектории изменило "+pct("path")+" пикселей, сырых датчиков "+pct("sensors")+", команд "+pct("commands")+
              ". Яркость карты показывает величину изменения. О том, снизилась ли ошибка, судят по сравнению с резким эталоном.</p>")


def choices(sheet,tab,num,ci):
    root=HERE/"sharp-hypotheses"
    path=root/"validation-gains.csv"
    if not path.is_file():return
    report=rows(path);q={(r["model_before"],r["condition_before"],r["model_after"],r["condition_after"]):r for r in report}
    gains=[("Картинка","reference","anchor_mse","rgb","native","Замороженная картинка"),
           ("Картинка + траектория камеры","rgb","native","path","native","Картинка с обученным выбором"),
           ("Картинка + траектория камеры + команды","path","native","path_commands","native","Картинка + траектория камеры"),
           ("Картинка + траектория камеры + команды + датчики","path_commands","native","full","native","Картинка + траектория камеры + команды"),
           ("Картинка + траектория камеры + команды + датчики","path_sensors","native","full","native","Картинка + траектория камеры + датчики")]
    table=[]
    for inputs,m0,c0,m1,c1,base in gains:
        r=q[m0,c0,m1,c1]
        table.append([inputs,base,num(float(r["mse_base"]),3),num(float(r["mse_new"]),3),ci(r)])
    full=q["reference","anchor_mse","full","native"]
    oracle=q["reference","anchor_mse","reference","best_single_tile_mse"]
    specific=""
    events=root/"event-gains.csv"
    if events.is_file():
        event=next(r for r in rows(events) if r["cohort"]=="cmd_near_contact" and r["reference"]=="donor_commands")
        interaction=next(r for r in rows(root/"event-interactions.csv") if r["cohort"]=="cmd_near_contact" and r["reference"]=="donor_commands")
        specific=("<p>При одних полных весах верная команда вместо выключенной снизила MSE на "+ci(q["full","no_commands","full","native"])+
                  ", вместо чужой команды похожей амплитуды — на "+ci(q["full","donor_commands","full","native"])+
                  ". На "+event["frames"]+" сильном кадре со сменой команды возле контакта лапы верная команда вместо чужой дала "+ci(event)+
                  ". Разница этого эффекта с остальными сильными кадрами составляет "+num(float(interaction["event_minus_other_pp"]),3)+" п. п. ["+
                  num(float(interaction["low"]),3)+"; "+num(float(interaction["high"]),3)+"]. Это исследовательское сравнение на шести семействах одного рельефа.</p>")
    sheet("Помогают ли данные выбрать резкие детали среди пяти восстановлений?",
          "<p>Один зафиксированный DeepBlind с оконной обработкой и 4800 шагами обучения даёт исходную картинку. Четыре дополнительные "
          "резкие версии оценивают одни и те же сети по RGB. Отдельно обученный блок каждой строки смешивает те же пять кандидатов по "
          "участкам 8×8. 1155 сильных кадров, шесть валидационных семейств, один старт. Траектория предсказана по датчикам.</p>"+
          tab(["Прямые входы надстройки DeepBlind","Версия сравнения","MSE сравнения","MSE результата","Снижение MSE [95% ДИ]"],table)+
          "<p>Полная модель относительно замороженной сильной RGB-основы дала "+ci(full)+". Привилегированный выбор одного из пяти вариантов "
          "для каждого участка по эталону дал "+ci(oracle)+". Этот выбор показывает пригодность самих кандидатов для восстановления. "
          "В рабочем режиме один кадр собирается по вероятностям, предсказанным без эталона. "
          '<a href="https://openaccess.thecvf.com/content_ICCV_2017/papers/Rupprecht_Learning_in_an_ICCV_2017_paper.pdf">Rupprecht и соавторы, ICCV 2017</a>.</p>'+specific)
    if (root/"absolute-quality.csv").is_file() and (root/"same-crops.png").is_file():
        measures=rows(root/"absolute-quality.csv")
        lookup={r["arm"]:r for r in measures}
        rgb,complete=lookup["rgb"],lookup["full"]
        sheet("Как выглядят варианты выбора из пяти восстановлений на одном кадре?",
              "<p>Один участок во всех восьми изображениях, первый сильный кадр по порядку маршрута. Траектория камеры предсказана по датчикам. "
              "На 1155 сильных кадрах пять вариантов имеют по "+num(int(complete["parameters"])/1e6,3)+" млн параметров. "
              "Выбор только по картинке даёт PSNR "+num(float(rgb["psnr"]),3)+" дБ и SSIM "+num(float(rgb["ssim"]),5)+
              ", по всем входам — "+num(float(complete["psnr"]),3)+" дБ и "+num(float(complete["ssim"]),5)+".</p>"+
              '<img alt="Один и тот же центр кадра для сравниваемых моделей" style="display:block;width:76%;max-height:430px;object-fit:contain;margin:auto" src="sharp-hypotheses/same-crops.png">'+
              "<p>Время от подготовки полученных пакетов до выдачи RGB на общей рабочей станции — "+num(float(rgb["median_packet_to_rgb_ms"]),1)+" мс для выбора по картинке и "+
              num(float(complete["median_packet_to_rgb_ms"]),1)+" мс для полного входа. Приведены медианы девяти измерений.</p>")
    repeat=root/"replication/three-seed-gains.csv"
    if repeat.is_file():
        rr=[r for r in rows(repeat) if r["cohort"]=="strong"]
        tags={"strong_rgb":"Все входы сверх сильнейшей картинки","trajectory":"Траектория сверх картинки","commands_after_path":"Команды сверх картинки и траектории","raw_after_commands":"Датчики сверх картинки, траектории и команд","commands_after_raw":"Команды сверх картинки, траектории и датчиков"}
        sheet("Повторился ли выигрыш выбора резких деталей при трёх обучениях?",
              "<p>Каждый старт включает собственный исходный RGB-деблюрер, обучение четырёх вариантов деталей и пять селекторов. Все три старта оцениваются на тех же 1155 валидационных кадрах шести семейств.</p>"+
              tab(["Прямое сравнение входов","Снижение MSE [ДИ по семействам]","С учётом разброса обучений, 95% ДИ","Стартов с выигрышем"],
                  [[tags[r["comparison"]],ci(r),"["+num(float(r["crossed_low"]),3)+"; "+num(float(r["crossed_high"]),3)+"]",r["positive_starts"]+" из 3"] for r in rr if r["comparison"] in tags]))


def choice_controller(sheet,tab,num):
    root=HERE/'sharp-hypotheses/replication'
    if not (root/'controller-gains.csv').is_file():return
    effects={(r['comparison'],r['cohort']):r for r in rows(root/'controller-gains.csv')}
    def crossed(r):
        return num(float(r['gain']),4)+'% ['+num(float(r['crossed_low']),4)+'; '+num(float(r['crossed_high']),4)+']'
    table=[]
    methods=[('Задание скорости корпуса прямо в деблюрер','body'),('Целевые углы суставов прямо в деблюрер','joint_targets'),
             ('План поворота прямо в деблюрер','plan'),('Своевременная доставка того же плана вместо задержки на 250 мс','timely_plan'),
             ('Вся история команд прямо в деблюрер','direct_commands'),('Команды только через предсказатель траектории','commands_in_path_only'),
             ('Вся история команд обоими путями','both_paths')]
    for label,key in methods:
        table.append([label,crossed(effects[key,'strong']),crossed(effects[key,'cmd_near_contact'])])
    diff=next(r for r in rows(root/'controller-interactions.csv') if r['comparison']=='body')
    body=('<p>DeepBlind выбирает смесь из пяти вариантов восстановления на каждом участке 8×8. Все три старта получили одну и ту же проверку на фиксированных весах. '
          'Картинка и сырые датчики одинаковы. В первых пяти строках траектория предсказана только по датчикам. '
          'Отдельный источник сравнивается с его отключением при сохранении остальных прямых команд. В последних двух строках базой служит система с отключёнными командами в обоих путях. '
          'Для проверки косвенного пути траектория заменена при оценке. Надстройка исходно обучалась с траекторией по датчикам.</p>'+
          tab(['Как изменился вход при тех же весах','Снижение MSE на всех 1155 сильных кадрах',
               'Снижение MSE на 231 сильном кадре со сменой команды возле контакта лапы'],table)+
          '<p>Задание скорости корпуса помогло возле контакта во всех трёх обучениях. Разность его эффекта между этими и остальными сильными кадрами — '+
          num(float(diff['event_minus_other_pp']),4)+' п. п. ['+num(float(diff['crossed_low']),4)+'; '+num(float(diff['crossed_high']),4)+
          ']. Приведены 95% интервалы с повторной выборкой шести валидационных семейств и трёх стартов.</p>')
    sheet('Какая команда помогла при смене движения возле контакта лапы?',body)


def exemplars(sheet,tab,num,ci):
    root=HERE/"exemplar-memory"
    path=root/"validation-gains.csv"
    if not path.is_file():return
    values={(r["model_before"],r["condition_before"],r["model_after"],r["condition_after"]):r for r in rows(path)}
    def pair(a,b):return values[a,"native",b,"native"]
    anchor=values["reference","anchor_mse","full","native"]
    ideal=values["reference","anchor_mse","reference","best_single_tile_mse"]
    fallback=""
    if read(root/"fits/full/done.json")["step"]==0:
        fallback=" По исторической валидации для полного входа выбран исходный неизменённый RGB. В этой строке телеметрия не меняет ни одного пикселя."
    conditions=[("Картинка","Картинка + траектория камеры",pair("rgb","path")),
                ("Картинка + траектория камеры","Картинка + траектория камеры + команды",pair("path","path_commands")),
                ("Картинка + траектория камеры + команды","Картинка + траектория камеры + команды + датчики",pair("path_commands","full")),
                ("Картинка + траектория камеры + датчики","Картинка + траектория камеры + датчики + команды",pair("path_sensors","full"))]
    sheet("Помогают ли сигналы выбрать резкую деталь из учебных примеров?",
          "<p>Замороженный DeepBlind второй серии восстанавливает RGB по картинке. Надстройка для каждого участка 8×8 находит 16 похожих учебных участков и по разрешённым входам взвешивает их поправки к резкой картинке. Она может сохранить исходный результат. Все варианты используют одни и те же 38 016 примеров из 12 учебных семейств. Траектория предсказана по датчикам. 1155 сильных кадров шести других валидационных семейств, один старт.</p>"+
          tab(["Прямые входы до добавления","Прямые входы после добавления","MSE до","MSE после","Снижение MSE [95% ДИ]"],
              [[a,b,num(float(r["mse_base"]),3),num(float(r["mse_new"]),3),ci(r)] for a,b,r in conditions])+
          "<p>Полный вариант относительно исходного сильного RGB дал "+ci(anchor)+", относительно своей версии, выбирающей учебные примеры только по картинке, "+ci(pair("rgb","full"))+
          "."+fallback+" При выборе одного примера для каждого участка по резкому эталону снижение MSE относительно исходного RGB составило "+ci(ideal)+
          ". В рабочем режиме эталон доступен только на этапе обучения. "
          '<a href="https://cs.brown.edu/people/lbsun/GoodPriors2014/goodpriors_eccv2014.pdf">Sun и соавторы, ECCV 2014</a>.</p>')


def projected_examples(sheet,tab,num,ci):
    root=HERE/"exemplar-projection"
    if not (root/"oracle-gains.csv").is_file():return
    oracle={r["prediction"]:r for r in rows(root/"oracle-gains.csv")}
    body=("<p>1155 сильных кадров шести валидационных семейств. После исходного RGB-деблюрера в каждом участке 8×8 можно сохранить исходное восстановление или смешать его с 16 найденными учебными поправками. Эталон помогает оценить запас качества этого набора.</p>"+
          "<p>Идеальный выбор одного из 17 вариантов даёт "+ci(oracle["hard_mse"])+". Выбор лучшего между этим вариантом и найденной смесью после округления RGB8 даёт "+ci(oracle["achieved_mse"])+
          ". Даже при доступном эталоне выигрыш любой выпуклой смеси этих кандидатов ограничен сверху значением "+ci(oracle["certified_lower_mse"])+". Все три числа приведены относительно одного сильного RGB-деблюрера.</p>")
    done=root/"validation-gains.csv"
    if done.exists():
        metrics={(r["before_recipe"],r["before_arm"],r["before_condition"],r["after_recipe"],r["after_arm"],r["after_condition"]):r for r in rows(done)}
        table=[]
        labels={"ordinary":"Обучение по ошибке резкого кадра","distilled":"Та же ошибка и обучение по эталонной смеси"}
        for mode,desc in labels.items():
            def at(x,a,y,b):return metrics[x,a,"native",y,b,"native"]
            table.append([desc,ci(at("anchor","rgb",mode,"full")),ci(at(mode,"rgb",mode,"path")),ci(at(mode,"path",mode,"path_commands")),
                          ci(at(mode,"path_commands",mode,"full")),ci(at(mode,"path_sensors",mode,"full"))])
        body+=tab(["Как обучали селектор DeepBlind","Все входы сверх исходного RGB","Траектория сверх картинки","Команды сверх картинки и траектории","Датчики сверх картинки, траектории и команд","Команды сверх картинки, траектории и датчиков"],table)
        effect=metrics["ordinary","full","native","distilled","full","native"]
        body+="<p>При одинаковом полном входе дополнительное обучение по эталонной смеси изменило MSE с "+num(float(effect["mse_base"]),3)+" до "+num(float(effect["mse_new"]),3)+". Снижение ошибки "+ci(effect)+". Траектория во всех строках предсказана по датчикам.</p>"
    sheet("Сколько резких деталей есть среди примеров и учится ли деблюрер их выбирать?",body)


def history_bottleneck(sheet,tab,num,ci):
    root=HERE/'exemplar-history';file=HERE/'exemplar-memory/history-compression.csv'
    if not file.is_file():return
    values={r["field"]:r for r in rows(file) if r["cohort"]=="strong" and r["split"]=="validation"}
    def percent(field):
        return num(float(values[field]["percent_energy_retained"]),1)+"%"
    body=("<p>В надстройке с 38 016 учебными участками десять отсчётов истории сжимаются до 12 компонент отдельно для датчиков и команд. "
          "На 1155 сильных кадрах шести валидационных семейств восстановили каждую историю по этим компонентам. "
          "Относительно среднего обучения сохранилось "+percent("plan_yaw")+" вариации запланированной угловой скорости, "
          +percent("joint_targets")+" целевых углов суставов, "+percent("contact_force")+" сил контакта ног и только "+percent("command_ages")+
          " возраста пакетов команд. Эти проценты описывают точность представления сигналов.</p>")
    result=root/"validation-gains.csv"
    if result.is_file():
        comparisons={(r["before_recipe"],r["before_arm"],r["before_condition"],r["after_recipe"],r["after_arm"],r["after_condition"]):r for r in rows(result)}
        arms={"path_commands":"Картинка + траектория камеры + команды","path_sensors":"Картинка + траектория камеры + датчики","full":"Картинка + траектория камеры + команды + датчики"}
        table=[]
        for arm,name in arms.items():
            r=comparisons["decoded",arm,"native","actual",arm,"native"]
            table.append([name,num(float(r["mse_base"]),3),num(float(r["mse_new"]),3),ci(r)])
        body+="<p>Обе модели получают один RGB и одну траекторию по датчикам. У обеих одинаковые слои, число параметров и бюджет обучения. В контрольной ветви признаки рассчитаны из сжатой истории, в проверяемой — из фактически поступивших пакетов. Сравнение измеряет MSE готового кадра.</p>"
        body+=tab(["Прямые входы надстройки DeepBlind","MSE, признаки из сжатой истории","MSE, признаки из доставленных пакетов","Снижение MSE [95% ДИ]"],table)
        q=comparisons["actual","full","decoded_age","actual","full","native"]
        content=comparisons["actual","full","decoded_content","actual","full","native"]
        rgb=comparisons["actual","rgb","native","actual","full","native"]
        body+="<p>При одних полных весах подача фактического возраста пакетов дала "+ci(q)+", а фактического содержания дополнительных признаков при том же возрасте — "+ci(content)+". Для всей надстройки с измеренными признаками MSE составила "+num(float(rgb["mse_new"]),3)+" против "+num(float(rgb["mse_base"]),3)+" у варианта только по картинке. В этом опыте точная передача возраста пакетов сама по себе не дала измеримого улучшения кадра.</p>"
    else:
        body+="<p>Для проверки влияния на резкий RGB обучаются два селектора одинаковой ёмкости. Один получает показатели опоры и времени из доставленных пакетов, второй — те же показатели после восстановления из 12 компонент.</p>"
    sheet("Что теряется при сжатии телеметрии и как это влияет на резкий кадр?",body)


def mixture_limits(sheet,tab,num,ci):
    root=HERE/'sharp-hypotheses/mixture-limit'
    if not (root/'gains.csv').is_file():return
    effects={r['estimate']:r for r in rows(root/'gains.csv') if r['cohort']=='strong'}
    base=effects['tile_mixture']
    methods=[
        ('Одна смесь пяти цветов на участок 8×8','Получено с эталоном',effects['tile_mixture']),
        ('Любые веса на участок 8×8','Верхняя граница выигрыша',effects['tile_lower']),
        ('Смесь двух цветов отдельно в каждом пикселе','Получено с эталоном',effects['pixel_pair']),
        ('Отдельный выбор для каждого цветового канала','Верхняя граница выигрыша',effects['channel_guarded'])]
    signed=HERE/'detail-mixture/oracle-gains.csv'
    if signed.is_file():
        extra=next(r for r in rows(signed) if r['cohort']=='strong' and r['estimate']=='signed_feasible')
        methods.append(('Попиксельный выбор с изменением знака и амплитуды поправки','Получено с эталоном',extra))
    table=[[name,kind,num(float(r['mse_new']),2),ci(r)] for name,kind,r in methods]
    body=("<p>Исходный DeepBlind получает только картинку и даёт MSE "+num(float(base['mse_base']),2)+
          ". Четыре другие версии деталей тоже получены из этой картинки. Диагностика использует известный резкий кадр для выбора цветов. "
          "Сравниваем одни и те же 1155 сильных кадров, 12 маршрутов, шесть валидационных семейств. Чем ниже MSE, тем лучше.</p>"+
          tab(['Как собирается кадр','Что измерено','MSE или её нижняя граница','Снижение MSE или его верхняя граница [95% ДИ]'],table)+
          "<p>Если надстройка выбирает одну смесь на участок 8×8, цель 30% на этих кадрах находится за пределами её возможностей. "
          "Попиксельный выбор позволяет исправить больше ошибки у границ деталей. Верхняя граница при независимом выборе по цветовым каналам всё ещё ниже 30% на данной выборке, её интервал по семействам включает 30%.</p>")
    if signed.is_file():
        body+="<p>Последняя строка проверяет расширение диапазона поправок. Рабочая модель должна выбрать знак и величину по картинке, траектории, командам и датчикам до сравнения с эталоном.</p>"
    sheet("Ограничивает ли качество один выбор на участок 8×8?",body)


def learned_detail(sheet,tab,num,ci):
    root=HERE/'detail-mixture'
    if not (root/'validation-gains.csv').is_file():return
    records=rows(root/'validation-gains.csv')
    lookup={(r['before_recipe'],r['before_arm'],r['before_condition'],r['after_recipe'],r['after_arm'],r['after_condition']):r for r in records}
    names={'tile_bounded':'Участок 8×8, исходный диапазон','pixel_bounded':'Один пиксель, исходный диапазон',
           'tile_signed':'Участок 8×8, знаковая поправка','pixel_signed':'Один пиксель, знаковая поправка'}
    table=[]
    for model,name in names.items():
        key=(model,'rgb','native',model,'full','native')
        if key not in lookup:continue
        r=lookup[key]
        command=lookup[model,'path_sensors','native',model,'full','native']
        table.append([name,num(float(r['mse_base']),3),num(float(r['mse_new']),3),ci(r),ci(command)])
    if not table:return
    body=("<p>В каждой строке один и тот же вариант надстройки на замороженном DeepBlind. "
          "Сравниваем отдельно обученные версии равной ёмкости. Полный вход деблюрера — картинка + траектория камеры + команды + датчики. "
          "Траекторию во всех вариантах предсказывает одна сеть по датчикам. Оценка по целым RGB-кадрам после закрытия затвора. "
          "1155 сильных кадров, 12 маршрутов, шесть семейств валидации, один старт. Идея выбора коэффициентов в каждом пикселе опирается на работу по шумоподавлению серии кадров. "
          '<a href="https://openaccess.thecvf.com/content_CVPR_2020/papers/Xia_Basis_Prediction_Networks_for_Effective_Burst_Denoising_With_Large_Kernels_CVPR_2020_paper.pdf">Xia и соавторы, CVPR 2020</a>.</p>'+
          tab(['Как выбирается поправка','MSE при входе «картинка»','MSE при полном входе','Выигрыш полного входа сверх картинки [95% ДИ]',
               'Выигрыш команд сверх картинки + траектории камеры + датчиков [95% ДИ]'],table))
    k=('anchor','rgb','native','pixel_signed','full','native')
    if k in lookup:
        effect=lookup[k]
        body+="<p>При наиболее свободном попиксельном выборе знака полная версия относительно общей замороженной RGB-основы дала "+ci(effect)+"."
        for arm0,arm1,label in [('rgb','path','Траектория сверх картинки дала'),('path','path_commands','Команды сверх картинки и траектории дали'),
                                ('path_commands','full','Сырые датчики сверх картинки, траектории и команд дали')]:
            body+=" "+label+" "+ci(lookup['pixel_signed',arm0,'native','pixel_signed',arm1,'native'])+"."
        direct=lookup["pixel_signed","full","no_commands","pixel_signed","full","native"]
        donor=lookup["pixel_signed","full","donor_commands","pixel_signed","full","native"]
        body+=" В уже обученной полной модели подача правильных команд на одних весах дала "+ci(direct)+" по сравнению с отключением и "+ci(donor)+" по сравнению с чужой командой похожей амплитуды.</p>"
    else:
        body+="<p>Здесь приведены полностью оценённые комбинации. У варианта 8×8 в исходном диапазоне историческая валидация выбрала для полного входа исходный RGB без поправки.</p>"
    levels=root/'cohort-gains.csv'
    if levels.is_file() and (root/'cohort-interactions.csv').is_file():
        bounds={(r['recipe'],r['reference'],r['cohort']):r for r in rows(levels)}
        contrasts={(r['recipe'],r['reference'],r['cohort']):r for r in rows(root/'cohort-interactions.csv')}
        key=('pixel_bounded','no_body','cmd_near_contact')
        if key in bounds and key in contrasts:
            event,diff=bounds[key],contrasts[key]
            body+="<p>У попиксельного варианта в исходном диапазоне при одних полных весах включение задания скорости корпуса дало "+ci(event)+" на "+event['frames']+" сильном кадре со сменой команды возле контакта лапы. Разность эффектов между этими и остальными сильными кадрами — "+num(float(diff['event_minus_other_pp']),3)+" п. п. ["+num(float(diff['low']),3)+"; "+num(float(diff['high']),3)+"]. Это исследовательская оценка на шести семействах.</p>"
    sheet("Сколько дали реальные сигналы при выборе резкой детали?",body)
    chosen=root/'repetition/selection.json'
    if chosen.is_file():
        import json
        winner=json.loads(chosen.read_text())['full']
        audit=root/'audit'/winner
        if (audit/'quality.csv').is_file() and (audit/'same-crops.png').is_file():
            quality={r['arm']:r for r in rows(audit/'quality.csv')}
            rgb,full=quality['rgb'],quality['full']
            sheet('Как выглядит результат выбранной попиксельной надстройки?',
                  '<p>По исторической валидации для полного входа выбрана надстройка «'+names[winner]+
                  '». Показан один и тот же центральный участок первого сильного кадра по порядку маршрутов. Исходная картинка и резкий эталон приведены рядом с пятью вариантами модели. Все траектории предсказаны по датчикам.</p>'+
                  '<img alt="Один и тот же участок для пяти наборов входов" style="display:block;width:75%;max-height:430px;object-fit:contain;margin:auto" src="detail-mixture/audit/'+winner+'/same-crops.png">'+
                  '<p>На 1155 сильных кадрах вариант только по картинке дал PSNR '+num(float(rgb['psnr']),3)+' дБ и SSIM '+num(float(rgb['ssim']),5)+
                  ', полный вход — '+num(float(full['psnr']),3)+' дБ и '+num(float(full['ssim']),5)+'. Обе версии имеют '+num(int(full['parameters'])/1e6,3)+
                  ' млн параметров. Медианное время от подготовки пакетов до RGB — '+num(float(rgb['median_packet_ms']),1)+' и '+num(float(full['median_packet_ms']),1)+
                  ' мс соответственно. Измерено на рабочей станции при параллельных заданиях. Полные показатели всех пяти вариантов сохранены в detail-mixture/audit/'+winner+'/quality.csv.</p>')
    repeated=root/'repetition/three-seed-gains.csv'
    if repeated.is_file():
        report={(r['before'],r['after']):r for r in rows(repeated)}
        strongest=report['strong_rgb','full']
        ref='Замороженный DeepBlind только по картинке' if strongest['strong_rgb_recipe']=='anchor' else names[strongest['strong_rgb_recipe']]
        cases=[('Полный вход сверх выбранной RGB-модели','strong_rgb','full'),('Полный вход сверх картинки с той же надстройкой','rgb','full'),
               ('Траектория камеры сверх картинки','rgb','path'),('Команды сверх картинки и траектории камеры','path','path_commands'),
               ('Датчики сверх картинки, траектории камеры и команд','path_commands','full'),
               ('Команды сверх картинки, траектории камеры и сырых датчиков','path_sensors','full')]
        table=[]
        for line,a,b in cases:
            row=report[a,b]
            table.append([line,num(float(row['mse_base']),3),num(float(row['mse_new']),3),ci(row),row['positive_starts']+' из 3'])
        sheet('Повторяется ли польза пространственных поправок при трёх обучениях?',
              '<p>По исторической валидации для полного входа выбрана надстройка «'+names[strongest['full_recipe']]+
              '», для сравнения по картинке — «'+ref+'». Каждый старт включает собственные веса модели по картинке и собственный генератор деталей. '
              'Оценка на тех же 1155 сильных валидационных кадрах, шесть семейств, три отдельных обучения.</p>'+
              tab(['Какой сигнал добавили к входам деблюрера','MSE до','MSE после','Снижение MSE [95% ДИ семейств]','Положительных стартов'],table)+
              '<p>Смена и семейства, и старта в дополнительном бутстрэпе дала интервал для полной модели сверх выбранного RGB ['+
              num(float(strongest['crossed_low']),3)+'; '+num(float(strongest['crossed_high']),3)+']%. Каждый из этих маршрутов уже участвовал в разработке.</p>')


def grouped_detail(sheet,tab,num,ci):
    root=HERE/'edge-groups'
    if not (root/'oracle-gains.csv').is_file():return
    measured=rows(root/'validation-gains.csv') if (root/'validation-gains.csv').is_file() else []
    table=[]
    for r in rows(root/'oracle-gains.csv'):
        full=next((v for v in measured if v['recipe']==r['recipe'] and v['before']=='frozen_rgb' and v['after']=='full'),None)
        alone=next((v for v in measured if v['recipe']==r['recipe'] and v['before']=='rgb' and v['after']=='full'),None)
        label='Одни коэффициенты на весь кадр' if r['recipe']=='global_coeff' else 'Отдельные коэффициенты для 17 групп границ'
        table.append([label,ci(r),ci(full) if full else 'Оценивается',ci(alone) if alone else 'Оценивается'])
    body=("<p>Одна гипотеза состоит в том, что датчиков и команд достаточно для выбора нескольких поправок на кадр. "
          "В одном варианте выбор общий, во втором сходные по силе и направлению границы получают одну поправку. "
          "Группы определяются по изображению. В обоих вариантах разрешено менять знак поправки. Сравнение охватывает все 1155 сильных кадров шести валидационных семейств. "
          "Полная модель получает картинку + прогноз траектории камеры по датчикам + команды + сырые датчики.</p>"+
          tab(['Как разделены пиксели','Выигрыш относительно сильного RGB при подборе по резкому эталону',
               'Выигрыш полной рабочей модели относительно того же сильного RGB','Выигрыш полного входа сверх картинки в той же архитектуре'],table)+
          "<p>Первый столбец выигрыша показывает, какую поправку удалось подобрать при знании резкой картинки. "
          "Два следующих столбца измеряют, какую поправку можно выбрать по фактически доступным входам. Везде приведено снижение MSE и 95% ДИ по семействам.</p>")
    bounds=root/'bound-gains.csv'
    if bounds.is_file():
        limits={r['recipe']:r for r in rows(bounds) if r['cohort']=='strong'}
        body+="<p>Для любых допустимых коэффициентов строгая верхняя граница выигрыша на этих кадрах составляет "+ci(limits['global_coeff'])+" при единой поправке на кадр и "+ci(limits['edge_coeff'])+" при делении на 17 групп. Граница учитывает ограничение яркости и округление RGB8.</p>"
    sheet("Достаточна ли одна поправка для всех похожих границ кадра?",body)


def candidate_inputs(sheet,tab,num,ci):
    root=HERE/'conditioned-candidates';file=root/'validation-gains.csv'
    if not file.is_file():return
    effects={(r['recipe'],r['before'],r['after']):r for r in rows(file)}
    table=[]
    names={'routing_inputs':'При смешивании вариантов резкого RGB','generation_inputs':'При построении вариантов резкого RGB',
           'both_inputs':'При построении и смешивании вариантов'}
    for recipe,label in names.items():
        if (recipe,'rgb','full') not in effects:continue
        r=effects[recipe,'rgb','full']
        table.append([label,num(float(r['mse_base']),3),num(float(r['mse_new']),3),ci(r),ci(effects[recipe,'path_sensors','full'])])
    if not table:return
    body=('<p>Все три варианта DeepBlind содержат генератор резких деталей и блок, который их смешивает. '
          'Полный вход — картинка + прогноз траектории камеры по датчикам + команды + сырые датчики. Строки различаются тем, где именно эти три дополнительных сигнала используются. '
          'Число параметров, стартовые RGB-веса и обучающие кадры одинаковы. У версий только по картинке оба блока видят один и тот же RGB, поэтому у трёх строк общий RGB-контроль. '
          '1155 сильных кадров шести валидационных семейств, один старт.</p>'+
          tab(['Где используются дополнительные входы','MSE при входе «картинка»','MSE при полном входе','Выигрыш полного входа сверх картинки [95% ДИ]',
               'Выигрыш команд сверх картинки + траектории камеры + датчиков [95% ДИ]'],table))
    branches=root/'branch-gains.csv'
    if branches.is_file():
        rr={(r['before'],r['after']):r for r in rows(branches)}
        body+=('<p>У двухпутной модели на одних весах и при одинаковых датчиках подача команд только в построение вариантов дала '+ci(rr['neither','generator'])+
               ', только в смешивание — '+ci(rr['neither','selector'])+', в оба блока — '+ci(rr['neither','both'])+'. Во всех трёх случаях базой служит тот же кадр с отключёнными прямыми командами.</p>')
    repeat=root/'repetition/three-seed-gains.csv'
    if repeat.is_file():
        trials={(r['before'],r['after']):r for r in rows(repeat)}
        total=trials['rgb','full'];direct=trials['path_sensors','full']
        body+=('<p>На 87 отдельных исторических кадрах для повторения выбрана схема «'+names[total['arch']]+
               '». На тех же 1155 сильных кадрах в среднем по трём независимым обучениям полный вход сверх своей RGB-версии дал '+
               ci(total)+', команды сверх картинки, траектории и датчиков — '+ci(direct)+'.</p>')
        seed=6261203
        import json
        fits=root/'repetition'/str(seed)/'fits'
        if all(json.loads((fits/f'{total["arch"]}-{arm}-{seed}'/'done.json').read_text())['best_step']==0 for arm in ('rgb','path','path_commands','path_sensors','full')):
            body+='<p>В третьем старте историческая валидация выбрала нулевой шаг для всех пяти входов. Этот старт дал одинаковый результат для всех входов.</p>'
        audit=root/'epoch-audit/learning-curves.csv'
        if audit.is_file():
            end={r['arm']:r for r in rows(audit) if r['step']=='1200'}
            passed=all(r['historical_replay_valid']=='True' for r in end.values())
            inp=next(r for r in rows(audit.parent/'input-gains.csv') if r['step']=='1200' and r['before']=='rgb' and r['after']=='full')
            message='Повторное обучение воспроизвело исторический выбор.' if passed else 'Повторное обучение вышло за заданный допуск воспроизведения.'
            body+='<p>'+message+' На разработочных маршрутах после принудительных 1200 шагов снижение MSE полной системы относительно нулевого шага составило '+ci(end['full'])+\
                  ', а относительно своей RGB-версии на тех же 1200 шагах — '+ci(inp)+'.</p>'
    sheet('Где деблюреру полезнее получать сигналы для резких деталей?',body)
