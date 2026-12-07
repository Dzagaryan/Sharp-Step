"""One searchable index of measured training attempts and their frame-level results."""
import csv
import json
from study_data import HERE,write_rows
from report_additions import display
REPOSITORIES={
    "telemetry-range/fits":("Величина пиков прямых команд и датчиков","Тот же DeepBlind с двумя решениями обратной задачи, исторические и 12 новых семейств, 1200 шагов","По датчикам"),
    "solution-calibration/fits":("Поправка к трём коэффициентам восстановления на участке 8×8","12 учебных семейств, обученная калибровка смаза, ещё 1600 шагов","По датчикам"),
    "local-shutter/fits":("Локальная оценка трёх цветовых поправок","12 учебных семейств, участки 8×8, 1600 шагов","По датчикам"),
    "shutter-likelihood/fits":("Обучаемая надёжность модели экспозиции","12 учебных семейств, яркость и градиенты, 1600 шагов","По датчикам"),
    "calibrated-exposure/fits":("Обучаемая поправка к внутренней экспозиции","12 учебных семейств, замороженный локальный деблюрер, 1600 дополнительных шагов","По датчикам"),
    "gate-initialization/fits":("Ненулевой начальный множитель при нулевых выходных свёртках","12 учебных семейств, orthogonal_updates, 1600 шагов","По датчикам"),
    "gate-calibration/fits":("Величина обученной общей поправки","Те же 12 семейств, меняется только один коэффициент после полного обучения","По датчикам"),
    "frame-adaptation/fits":("Подбор цветовых поправок по экспозиции текущего кадра","12 учебных семейств, дифференцируемый подбор на участках, 1600 шагов","По датчикам"),
    "context-selection/fits":("Выбор размера области изображения по смазу","12 учебных семейств, регрессия по всем 2376 сильным кадрам","По датчикам"),
    "edge-profile/fits":("Восстановление по контурам предметов","12 семейств, подбор цветов и положения границ, 1600 шагов","По датчикам"),
    "nested-edge/fits":("Расширение обученной RGB-модели контуров","12 семейств, фиксированная модель контуров по картинке, ещё 1600 шагов","По датчикам"),
    "single-rounding/fits":("Одно выходное округление","12 семейств, orthogonal_updates, 1600 шагов","По датчикам"),
    "luminance-gain/fits":("Обучаемая ахроматическая поправка","12 учебных семейств, регрессия по 2376 кадрам","По датчикам"),
    "round4/command-path/fits":("Серия 4, команды в предсказателе","Те же 12 учебных семейств, фиксированная RGB-основа, 1600 шагов","По датчикам и командам"),
    "balanced-development/training-comparison/fits":("Проверка состава учебных маршрутов","12 новых учебных семейств, по четыре на каждый рельеф, 1600 шагов","По датчикам"),
    "round4/fits":("Серия 4","Те же 12 учебных семейств, фиксированная RGB-основа, 1600 шагов","По датчикам"),
    "signed-confidence/fits":("Выбор знака рабочей фотометрической поправки","Те же 12 учебных семейств, фиксированные генераторы и 1600 шагов","По датчикам"),
    "integrated-radiometry/fits":("Восстановление по средней яркости за выдержку","Те же 12 учебных семейств, фиксированная RGB-основа, 1600 шагов","По датчикам"),
    "photometric-integral/fits":("Восстановление по изменению яркости в течение выдержки","12 учебных семейств, 1600 шагов, отбор по центральному RGB","По датчикам"),
    "latent-exposure/fits":("Восстановление резких видов начала и конца выдержки при обучении","12 учебных семейств, 1600 шагов, отбор по центральному RGB","По датчикам"),
    "coefficient-teacher/fits":("Обучение поправок к цвету по резкому эталону","12 учебных семейств, 1600 шагов","По датчикам"),
    "conditioned-candidates/fits":("Входы в генератор деталей и селектор","12 учебных семейств, по 1200 шагов, единый контроль только по картинке","По датчикам"),
    "edge-groups/fits":("Знаковые поправки по группам границ","12 новых учебных семейств, 1200 шагов","По датчикам"),
    "detail-mixture/fits":("Выбор пространственного масштаба и знака резких поправок","12 новых учебных семейств, 1600 шагов","По датчикам"),
    "sharp-hypotheses/fits":("Выбор между вариантами резкого RGB","12 семейств новых учебных манёвров, 2000 шагов","По датчикам"),
    "edge-spill/fits":("Вклад света из-за края в наблюдаемый кадр","Исходные и дополнительные учебные манёвры, 1200 шагов","По датчикам"),
    "outer-field/fits":("Восстановление с неизвестными пикселями за краем","Исходные и дополнительные учебные манёвры","По датчикам"),
    "fits":("Серия 1","Исходные маршруты","По датчикам"),
    "command-path/fits":("Серия 1, команды в предсказателе","Исходные маршруты","По датчикам и командам"),
    "round2/fits":("Серия 2","Исходные маршруты","По датчикам"),
    "round2/command-path/fits":("Серия 2, команды в предсказателе","Исходные маршруты","По датчикам и командам"),
    "near-walls/fits":("Восстановление с близкой оптической стеной","Те же обычные и дополнительные близкие сцены, 1200 шагов","По датчикам"),
    "paired-contrast/absolute/fits":("Абсолютная ошибка по паре дополнительных эталонов","Все обычные мини-пакеты и одна синтетическая пара ветвей для каждого из трёх примеров каждые три шага","По датчикам"),
    "paired-contrast/contrast/fits":("Разность двух эталонов при одной картинке","Те же обычные и дополнительные парные примеры","По датчикам"),
    "paired-contrast/random_sign/fits":("Случайный знак разности двух эталонов","Те же обычные и дополнительные парные примеры","По датчикам"),
    "ground-optics/fits":("Видимость пола и два оптических оператора","Исходные маршруты и 12 новых семейств, 1200 шагов","По датчикам"),
    "ambiguous-exposures/fits":("Пары с одинаковым смазанным RGB и разными эталонами","Обычные кадры и синтетические пары, 1200 шагов","По датчикам"),
    "internal-patches/fits":("Перенос деталей по похожим участкам двух масштабов","Исходные маршруты и 12 новых семейств, 1200 шагов","По датчикам"),
    "geometry-and-inputs/1200/fits":("Диагностика, истинные пять поз, 1200 шагов","Исходные маршруты и 12 новых семейств","Истинные позы симулятора"),
    "geometry-and-inputs/4800/fits":("Диагностика, истинные пять поз, 4800 шагов","Исходные маршруты и 12 новых семейств","Истинные позы симулятора"),
    "self-shutter/fits":("Воспроизведение собственного смаза на обучении","Те же пары наблюдений и 1200 шагов","По датчикам"),
    "cross-shutter/fits":("Воспроизведение второго смаза на обучении","Те же пары наблюдений и 1200 шагов","По датчикам"),
    "matched-exposures/fits":("Парные экспозиции с общей резкой картинкой","Исторические маршруты и 12 новых семейств; обычная MSE","По датчикам"),
    "consistent-exposures/fits":("Парное согласование восстановлений","Те же пары экспозиций и контрольных окон; MSE и штраф за расхождение","По датчикам"),
    "crossed-exposures/fits":("Независимое сочетание движения и сцены","Исходные и 12 новых семейств, альтернативные смазы тех же резких кадров","По датчикам"),
    "calibration/fits":("Проверка дополнительных обучающих манёвров","Исходные и 12 новых семейств","По датчикам"),
    "long-budget/fits":("Бюджет 4800 шагов","Исходные и 12 новых семейств","По датчикам"),
    "appearance/fits":("Рандомизация рисунков материалов","Исходные и 12 новых семейств с двумя видами материалов","По датчикам"),
    "subpixel-fits":("Субпиксельный пилот","Исходные маршруты и четыре фазы резкой картинки","По датчикам"),
    "oracle/fits":("Диагностика точного движения","Исходные маршруты","Истинные позы симулятора"),
    "round3/fits":("Серия 3","Исходные и 12 новых семейств","По датчикам"),
    "factorial/fits":("Валидация восьми сочетаний входов при одних весах","Исходные маршруты, обучение при независимом выключении трёх модальностей","По датчикам"),
    "mixed-switches/fits":("Независимое переключение путей команд","Исходные маршруты","Чередование источников в обучении, оба источника в валидации")}
def training_setting(record):
    history=record['history']
    if 'selected_scale' in record:
        return 'Подбор множителя на обученных весах','×'+str(record['selected_scale'])
    if 'penalty' in history[-1]:
        return 'Прямое решение регрессии','λ='+str(record['penalty'])
    return history[-1]['step'],min(history,key=lambda t:t['val_mse'])['step']


def build(labels,inputs):
    result=[]
    repos=dict(REPOSITORIES)
    for domain,repeat in [('sharp-hypotheses','replication'),('detail-mixture','repetition'),('conditioned-candidates','repetition')]:
        for path in (HERE/domain/repeat).glob('*/fits'):
            purpose,training,source=REPOSITORIES[domain+'/fits']
            repos[str(path.relative_to(HERE))]=(purpose+' · повторное обучение',training,source)
    for path in (HERE/"round4/rgb-controls").glob("*/fits"):
        repos[str(path.relative_to(HERE))]=("Повторное обучение RGB-базы четвёртой серии","12 учебных семейств, 1600 шагов","—")
    for path in (HERE/"round3/command-path").glob("*/fits"):
        repos[str(path.relative_to(HERE))]=("Серия 3, команды в предсказателе",display(path.parent.name,labels),"По датчикам и командам")
    for path in (HERE/"round3/command-path").glob("phase__phase"):
        repos[str(path.relative_to(HERE))]=("Серия 3, команды в предсказателе","Пилот по четырём фазам","По датчикам и командам")
    for loc,(purpose,data,source) in repos.items():
        for file in sorted((HERE/loc).glob("*/done.json")):
            r=json.loads(file.read_text());name=r["architecture"];arm=r["arm"]
            if name=="candidate_bank":continue
            steps,chosen=training_setting(r)
            result.append(dict(experiment=purpose,architecture=name,model=display(name,labels),arm=arm,deblurrer_inputs=inputs[arm],training_routes=data,
                               trajectory_source="—" if arm=="rgb" else source,seed=r["seed"],parameters=r["parameters"],
                               steps=steps,best_step=chosen,
                               validation_family_mse=r["best"],weights=str((file.parent/"best.pt").relative_to(HERE)),
                               validation_frames=str((file.parent/"validation.csv").relative_to(HERE))))
    patch=HERE/"patch-prior"
    if (patch/"historical-gains.csv").is_file():
        with (patch/"historical-gains.csv").open() as stream:
            per_arm={r["arm"]:r for r in csv.DictReader(stream)}
        conf=json.loads((patch/"fit.json").read_text())
        frozen=json.loads((HERE/"round2/fits/usr-rgb-6261201/done.json").read_text())["parameters"]
        for arm,r in per_arm.items():
            result.append(dict(experiment="Локальный словарь мелких деталей",architecture="patch_prior",
                model="Регрессия участков 4 × 4 после замороженного RGB DeepBlind",arm=arm,deblurrer_inputs=inputs[arm],
                training_routes="Замороженный RGB обучен на исходных маршрутах; словарь на 12 отдельных семействах",
                trajectory_source="—" if arm=="rgb" else "По датчикам",seed=126206,
                parameters=frozen+conf["parameters_per_arm"],steps="Прямое решение регрессии",best_step="—",
                validation_family_mse=r["mse_new"],weights="patch-prior/models.joblib",validation_frames="patch-prior/historical-frames.csv"))
    for r in result:
        r["parameter_detail"]=""
    if (patch/"fit.json").is_file() and any(r["architecture"]=="patch_prior" for r in result):
        import joblib
        obj=joblib.load(patch/"models.joblib")
        shared=obj["anchors"].cluster_centers_.size+2*obj["signal_scaler"].mean_.size
        for scale,proj in obj["processors"].values():
            shared+=2*scale.mean_.size+proj.components_.size+proj.mean_.size+proj.explained_variance_.size
        for r in result:
            if r["architecture"]!="patch_prior":continue
            local=obj["fits"][r["arm"]][0]
            preprocessing=shared+2*local.mean_.size
            r["parameters"]+=preprocessing
            r["parameter_detail"]=f"Замороженный DeepBlind, 319488 коэффициентов регрессии и {preprocessing} чисел визуального словаря, нормировки и PCA."
    ground=HERE/"ground-plane"
    if any(r["architecture"]=="ground" for r in result):
        import joblib
        for arm in inputs:
            path=ground/(arm+".joblib")
            if not path.is_file():continue
            bank=joblib.load(path)
            linear=bank["regression"]
            learned=linear.coef_.size+linear.intercept_.size
            stats=2*bank["scaler"].mean_.size
            for r in result:
                if r["architecture"]=="ground" and r["arm"]==arm:
                    r["parameters"]+=learned
                    r["parameter_detail"]=f"Включены {learned} коэффициентов линейной оценки плоскости. Нормировка дополнительно хранит {stats} констант."
    for file in sorted([*(HERE/"exemplar-memory/fits").glob("*/done.json"),*(HERE/"exemplar-projection/fits").glob("*/*/done.json"),
                        *(HERE/"exemplar-history/fits").glob("*/*/done.json")]):
        arm=file.parent.name
        method=file.parent.parent.name
        if method=="fits":method="memory"
        title={"memory":"Выбор поправки по похожим учебным участкам","ordinary":"Смесь ограниченных по яркости учебных поправок",
               "distilled":"Выбор учебных поправок с обучением по эталонным весам",
               "decoded":"Учебные примеры с восстановленными признаками контакта и возраста пакетов",
               "actual":"Учебные примеры с измеренными признаками контакта и возраста пакетов"}[method]
        rec=json.loads(file.read_text())
        anchor=json.loads((HERE/"sharp-hypotheses/anchor.json").read_text())
        base=json.loads((HERE/anchor["weights"]).with_name("done.json").read_text())
        result.append(dict(experiment="Память участков учебных кадров",architecture="exemplar_"+method,model=title,
            arm=arm,deblurrer_inputs=inputs[arm],training_routes="12 учебных семейств, поиск всегда исключает семью учебного запроса",
            trajectory_source="—" if arm=="rgb" else "По датчикам",seed=6261201,parameters=base["parameters"]+rec["selector_parameters"],
            steps=rec["updates"],best_step=rec["step"],validation_family_mse=rec["selection_mse"],weights=str((file.parent/"best.pt").relative_to(HERE)),
            validation_frames=str((file.parent/"selected-frames.csv").relative_to(HERE)),parameter_detail="В число параметров включены нейронные сети. Все режимы дополнительно хранят один и тот же словарь из 38 016 учебных поправок (exemplar-memory/gallery.npz)."))
    gate=HERE/"local-confidence"
    if (gate/"historical/gains.csv").is_file():
        import joblib
        obj=joblib.load(gate/"gates.joblib")
        with (gate/"historical/gains.csv").open() as stream:
            per_arm={r["mode"]:r for r in csv.DictReader(stream)}
        base_size=sum(json.loads((HERE/"round2/fits"/f"usr-{t}-6261201"/"done.json").read_text())["parameters"] for t in ("rgb","path"))
        for arm in ("constant","path","path_commands","path_sensors","full"):
            if arm not in per_arm:continue
            trees=([] if arm=="constant" else [t.nodes for iteration in obj["models"][arm]._predictors for t in iteration])
            leaves=sum(int(t["is_leaf"].sum()) for t in trees)
            result.append(dict(experiment="Доверие к траекторной поправке по участкам",architecture="local_confidence",
                model="Два фиксированных DeepBlind и обучаемый коэффициент смеси в области 24 × 24",arm=arm,
                deblurrer_inputs=inputs["path" if arm=="constant" else arm],training_routes="Эксперты на исходных маршрутах; коэффициенты на 12 отдельных семействах",
                trajectory_source="По датчикам",seed=126206,parameters=base_size,steps=len(trees) if trees else "Прямое решение",
                best_step="—",validation_family_mse=per_arm[arm]["mse_new"],weights="local-confidence/gates.joblib",
                validation_frames="local-confidence/historical/scores.csv",parameter_detail=(
                      f"Две замороженные сети; дополнительно {len(trees)} деревьев, {sum(len(t) for t in trees)} узлов, {leaves} листьев, включая разбиения по признакам. Деревья не включены в число нейросетевых параметров." if trees else
                      "Две замороженные сети и один дополнительный постоянный коэффициент. Число параметров относится к сетям.")))
    write_rows(HERE/"all-runs.csv",result)
