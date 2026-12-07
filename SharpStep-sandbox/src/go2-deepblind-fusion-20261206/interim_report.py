"""Publish measured progress, with an explicit split/seed and separately identified baselines."""
import collections
import csv
import html
import json
import statistics
import subprocess
import tempfile
from pathlib import Path
from study_data import HERE, PREVIOUS
from fusion import NAMES
from screen import SEEDS
from report_additions import THIRD_LABELS, optical_section, appearance_section

LABELS={"gyro":"Выборки вдоль следа с визуальной поправкой","guide":"Динамический фильтр 3×3",
"flamingo":"Внимание к пакетам датчиков и команд","cmx":"Взаимная коррекция признаков",
"token":"Замена визуального признака","lag":"Задержка исполнения команды","contact":"Движение четырёх опор",
"hypotheses":"Выбор из трёх траекторий","spectrum":"Частотный фильтр по участкам","unroll":"Две итерации обратной проекции"}
ARMS=("rgb","path","path_commands","path_sensors","full")
def num(x,n=2):
    return f"{x:.{n}f}".replace(".",",")
def percent_interval(r):
    return num(float(r["gain"]),4)+'% ['+num(float(r["low"]),4)+'; '+num(float(r["high"]),4)+']'
def gain(new,ref):
    return 100*(1-new/ref)
def linked(url,label):
    return '<a href="'+html.escape(url,quote=True)+'">'+html.escape(label)+'</a>'
def tab(headers,rows):
    return '<table><thead><tr>'+''.join('<th>'+v+'</th>' for v in headers)+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(c)+'</td>' for c in r)+'</tr>' for r in rows)+'</tbody></table>'
def esc(v):return html.escape(str(v))
def main():
    sheets=[]
    def sheet(title,body):sheets.append('<section><h1>'+title+'</h1>'+body+'</section>')
    done={}
    for p in (HERE/"fits").glob("*/done.json"):
        r=json.loads(p.read_text());done[r["architecture"],r["arm"],r["seed"]]=r
    first={a:{arm:done[a,arm,SEEDS[0]]["best"] for arm in ARMS if (a,arm,SEEDS[0]) in done} for a in NAMES}
    full={k:v for k,v in first.items() if len(v)==len(ARMS)}
    lock_path=HERE/"freeze.json"
    frozen=json.loads(lock_path.read_text()) if lock_path.exists() else None
    status="Архитектуры и веса зафиксированы. Идёт проверка на 24 новых независимых семействах." if frozen else "Идёт выбор архитектур по валидации."
    body='<p><b>'+status+' Цели 30% и трёх последовательных прибавок по 10% пока не подтверждены.</b></p>'
    if full:
        if frozen:
            k=frozen["selected"]["full"];v=frozen["mean_validation"][k]
            rgb_name=frozen["baseline_rgb"]
            best_rgb=(frozen["archive_mean_validation"][rgb_name.removeprefix("archived-")] if rgb_name.startswith("archived-") else frozen["mean_validation"][rgb_name]["rgb"])
            body+='<p>На 87 сильных валидационных кадрах из шести семейств выбрана полная модель «'+LABELS[k]+'». Сильнейшую модель только по картинке дала надстройка «'+LABELS.get(rgb_name,rgb_name)+'». В таблице приведены средние по трём обучениям каждого финалиста.</p>'
        else:
            k,v=min(full.items(),key=lambda item:item[1]["full"])
            best_rgb=min(values["rgb"] for values in first.values() if "rgb" in values)
            body+='<p>На 87 сильных валидационных кадрах из шести семейств лучшая полная модель из уже обученных — «'+LABELS[k]+'». Результаты одного старта используются для выбора финалистов.</p>'
        lines=[("Все входы сверх лучшего RGB среди завершённых новых моделей",v["full"],best_rgb),("Все входы сверх RGB той же архитектуры",v["full"],v["rgb"]),("Траектория камеры сверх картинки",v["path"],v["rgb"]),("Команды сверх картинки и той же траектории",v["path_commands"],v["path"]),("Сырые датчики сверх картинки, той же траектории и команд",v["full"],v["path_commands"]),("Команды сверх картинки, той же траектории и сырых датчиков",v["full"],v["path_sensors"])]
        body+=tab(["Вопрос на валидации для DeepBlind","MSE сравнения","MSE с новым входом","Снижение MSE"],[[x,num(b,3),num(a,3),num(gain(a,b),3)+"%"] for x,a,b in lines])
    body+='<p>Выход всех вариантов — целый резкий кадр 384 × 216 в линейном RGB8. Входы доступны роботу к закрытию затвора. Порог сильного движения — 4,37 пикселя за выдержку 20 мс. Положительное снижение MSE означает меньшую ошибку.</p>'
    primary_path=HERE/"confirmation/primary-endpoint.json"
    if primary_path.exists():
        r=json.loads(primary_path.read_text())
        strong_group=str(r["frames"])+' кадров из '+str(r["routes"])+' маршрутов и '+str(r["families"])+' независимых семейств'
        body='<p><b>Независимый тест первой серии.</b> '+strong_group+'. Основной вопрос — на сколько снизилась MSE готового кадра при переходе от сильнейшей выбранной по валидации RGB-модели к полной системе. Каждая оценка включает три независимых обучения. Веса и выбор обеих архитектур зафиксированы до теста.</p>'
        body+=tab(["Модель DeepBlind","Прямые входы деблюрера","Источник траектории","MSE ↓"],[
            [LABELS.get(r["baseline"],r["baseline"]),"Картинка","—",num(r["base_mse"],3)],
            [LABELS[r["full"]],"Картинка + траектория камеры + команды + датчики","По датчикам",num(r["full_mse"],3)]])
        body+='<p><b>Снижение MSE '+num(r["gain"],2)+'%, парный 95%-й интервал ['+num(r["low"],2)+'%; '+num(r["high"],2)+'%].</b> Цели 30% '+('достигла' if r["gain"]>=30 else 'не достигла')+' точечная оценка. Нижняя граница интервала '+('превышает' if r["low"]>30 else 'ниже')+' 30%. Это сравнение двух полностью обученных систем. Для измерения вкладов траектории, команд и датчиков по отдельности выполняется проверка всех пяти наборов входов одной архитектуры на тех же кадрах.</p>'
        body+='<p>Полный кадр 384 × 216 в линейном RGB8. Время закрытия затвора ограничивает доступность всех входов. Основная выборка включает все кадры с длиной проекционного следа не менее 4,37 пикселя за выдержку 20 мс.</p>'
        available=HERE/"confirmation/available-contrasts.csv"
        if available.exists():
            with available.open() as f:
                contrasts={z["comparison"]:z for z in csv.DictReader(f)}
            direct=[("commands_after_trajectory","Команды поверх картинки и той же траектории"),("sensors_after_commands","Сырые датчики поверх картинки, траектории и команд"),("commands_after_sensors","Команды поверх картинки, траектории и сырых датчиков")]
            ready=[(contrasts[k],desc) for k,desc in direct if k in contrasts]
            if ready:
                body+=tab(["Что добавили непосредственно в выбранный DeepBlind","MSE до","MSE после","Снижение MSE [95% ДИ]"],[[desc,num(float(z["mse_ref"]),3),num(float(z["mse_new"]),3),num(float(z["gain"]),3)+"% ["+num(float(z["low"]),3)+"%; "+num(float(z["high"]),3)+"%]"] for z,desc in ready])
            k="command_path_retrained"
            if k in contrasts:
                z=contrasts[k]
                body+='<p>При одинаковом полном наборе прямых входов отдельное обучение с командами в <b>предсказателе траектории</b> изменило MSE с '+num(float(z["mse_ref"]),3)+' до '+num(float(z["mse_new"]),3)+'. Выигрыш этого дополнительного пути '+num(float(z["gain"]),3)+'% ['+num(float(z["low"]),3)+'%; '+num(float(z["high"]),3)+'%].</p>'
    sheet("Что уже измерено",body)
    head=["Надстройка DeepBlind","Картинка","Картинка + траектория камеры","Картинка + траектория камеры + команды","Картинка + траектория камеры + датчики","Картинка + траектория камеры + команды + датчики"]
    names2={"control":"Копия RGB-слоёв с условным входом","film":"Масштабирование и сдвиг каналов","prompt":"Условные пространственные шаблоны",
            "propagation":"Нелокальное распространение","guided_filter":"Направляемая линейная фильтрация","usr":"Два решения обратной задачи",
            "bottleneck":"Три общих вектора для обмена","embrace":"Выбор источника по каналам","bilinear":"Билинейное произведение","degradation":"Дискретная карта ядра смаза",
            "depth":"Непрерывная глубина по картинке","wavelet":"Три ориентированные полосы Хаара","steer":"Выборки вдоль следа и по нормали",
            "shutter":"Веса временных узлов","innovation":"Остаток непредсказуемой команды","kinematics":"Кинематика опорной ноги",
            "asynchronous":"Обновление по возрасту пакета","poisson":"Мультипликативное восстановление","alignment":"Сопоставление изображения с сигналом","teacher":"Обучение поправке к резкому эталону"}
    all_names={**{a:LABELS[a] for a in first},**names2}
    matrix={}
    for name in all_names:
        values={}
        root=HERE/("round2" if name in names2 else "")
        for arm in ARMS:
            file=root/"fits"/f"{name}-{arm}-{SEEDS[0]}"/"done.json"
            if file.exists():values[arm]=json.loads(file.read_text())["best"]
        if values:matrix[name]=values
    for path in (HERE/"round3/fits").glob("*/done.json"):
        rec=json.loads(path.read_text())
        if rec["seed"]!=SEEDS[0]:continue
        n=rec["architecture"];au="r3_"+n
        all_names[au]=THIRD_LABELS[n]+" · серия 3, 2400 шагов"
        matrix.setdefault(au,{})[rec["arm"]]=rec["best"]
    for path in (HERE/"round4/fits").glob(f"*-{SEEDS[0]}/done.json"):
        rec=json.loads(path.read_text())
        key="r4_"+rec["architecture"]
        all_names[key]=THIRD_LABELS[rec["architecture"]]+" · серия 4, 1600 шагов"
        matrix.setdefault(key,{})[rec["arm"]]=rec["best"]
    for path in (HERE/"balanced-development/training-comparison/fits").glob(f"*-{SEEDS[0]}/done.json"):
        rec=json.loads(path.read_text())
        key="balanced_"+rec["architecture"]
        all_names[key]=THIRD_LABELS[rec["architecture"]]+" · учебные семьи на трёх рельефах"
        matrix.setdefault(key,{})[rec["arm"]]=rec["best"]
    for folder,suffix in (("calibration","новые манёвры, 1200 шагов"),("long-budget","новые манёвры, 4800 шагов"),("appearance","новые материалы, 1200 шагов"),("crossed-exposures","движения и сцены пересочетаны, 1200 шагов"),("matched-exposures","две экспозиции одного эталона в мини-пакете"),("consistent-exposures","две экспозиции и штраф за расхождение"),("self-shutter","воспроизведение собственного смаза на обучении"),("cross-shutter","воспроизведение второго смаза на обучении"),("internal-patches","перенос похожих деталей с двух масштабов"),("ambiguous-exposures","обучение на одинаковом RGB с разными эталонами"),("ground-optics","обучаемая видимость пола и два оптических оператора"),("near-walls","обучение в обычных и близких сценах"),("outer-field","1200 шагов на обычных и дополнительных манёврах"),("edge-spill","1200 шагов на обычных и дополнительных манёврах"),("sharp-hypotheses","замороженная сильная RGB-основа, 2000 шагов"),("paired-contrast/absolute","по двум дополнительным эталонам"),("paired-contrast/contrast","по разности двух эталонов"),("paired-contrast/random_sign","случайный знак разности двух эталонов")):
        for path in (HERE/folder/"fits").glob("*/done.json"):
            rec=json.loads(path.read_text())
            if rec["seed"]!=SEEDS[0]:continue
            n=rec["architecture"];au=folder+"_"+n
            if n=="candidate_bank":continue
            from report_additions import display
            all_names[au]=(display(n,LABELS) if folder in ("near-walls","outer-field") else names2[n] if n in names2 else THIRD_LABELS[n])+" · "+suffix
            matrix.setdefault(au,{})[rec["arm"]]=rec["best"]
    patch=HERE/"patch-prior/historical-gains.csv"
    if patch.is_file():
        with patch.open() as stream:pp=list(csv.DictReader(stream))
        matrix["patch_prior"]={r["arm"]:float(r["mse_new"]) for r in pp}
        all_names["patch_prior"]="Словарь мелких деталей на выходе замороженного RGB-деблюрера"
    for key,subdir,title in (("exemplar_memory","exemplar-memory/fits","Выбор деталей из 38 016 учебных примеров"),
            ("exemplar_ordinary","exemplar-projection/fits/ordinary","Смесь ограниченных по яркости учебных примеров"),
            ("exemplar_distilled","exemplar-projection/fits/distilled","Смесь учебных примеров с обучением по эталонным весам"),
            ("exemplar_decoded","exemplar-history/fits/decoded","Выбор примеров по восстановленной истории контакта и возраста пакетов"),
            ("exemplar_actual","exemplar-history/fits/actual","Выбор примеров по доставленной истории контакта и возраста пакетов")):
        memory={}
        for arm in ARMS:
            finished=HERE/subdir/arm/"done.json"
            if finished.is_file():memory[arm]=json.loads(finished.read_text())["selection_mse"]
        if memory:
            all_names[key]=title+" поверх сильнейшего RGB второй серии"
            matrix[key]=memory
    for path in [*(HERE/"detail-mixture/fits").glob("*/done.json"),*(HERE/"edge-groups/fits").glob("*/done.json"),
                 *(HERE/"conditioned-candidates/fits").glob("*/done.json"),*(HERE/"coefficient-teacher/fits").glob("*/done.json"),
                 *(HERE/"latent-exposure/fits").glob("*/done.json"),*(HERE/"photometric-integral/fits").glob("*/done.json"),
                 *(HERE/"integrated-radiometry/fits").glob("*/done.json"),*(HERE/"signed-confidence/fits").glob("*/done.json"),
                 *(HERE/"luminance-gain/fits").glob("*/done.json"),*(HERE/"single-rounding/fits").glob("*/done.json"),
                 *(HERE/"edge-profile/fits").glob("*/done.json"),*(HERE/"nested-edge/fits").glob("*/done.json"),
                 *(HERE/"context-selection/fits").glob("*/done.json"),*(HERE/"frame-adaptation/fits").glob("*/done.json"),
                 *(HERE/"gate-calibration/fits").glob("*/done.json"),*(HERE/"gate-initialization/fits").glob("*/done.json"),
                 *(HERE/"local-shutter/fits").glob("*/done.json"),*(HERE/"shutter-likelihood/fits").glob("*/done.json"),
                 *(HERE/"calibrated-exposure/fits").glob("*/done.json"),*(HERE/"solution-calibration/fits").glob("*/done.json")]:
        rec=json.loads(path.read_text())
        key=rec["architecture"]
        all_names[key]=THIRD_LABELS[key]+" поверх сильнейшего RGB второй серии"
        matrix.setdefault(key,{})[rec["arm"]]=rec["best"]
    for path in (HERE/'telemetry-range/fits').glob(f'*-{SEEDS[0]}/done.json'):
        rec=json.loads(path.read_text())
        key=rec['architecture']
        all_names[key]=THIRD_LABELS[key]
        if key not in matrix:
            matrix[key]={t:json.loads((HERE/'calibration/fits'/f'usr-{t}-{SEEDS[0]}'/'done.json').read_text())['best']
                         for t in ('rgb','path')}
        matrix[key][rec['arm']]=rec['best']
    phase={}
    for arm in ARMS:
        f=HERE/"subpixel-fits"/f"{arm}-{SEEDS[0]}"/"done.json"
        if f.exists():phase[arm]=json.loads(f.read_text())["best"]
    if phase:
        all_names["phase"]="Субпиксельное восстановление с обучением по четырём решёткам"
        matrix["phase"]=phase
    repeated=matrix.get("direct_mse",{})
    original=matrix.get("pixel_signed",{})
    same_scores=len(repeated)==len(ARMS) and all(t in original and num(repeated[t],3)==num(original[t],3) for t in ARMS)
    if same_scores:
        del matrix["direct_mse"]
        all_names["pixel_signed"]+=" (повтор с обычной RGB-потерей дал те же пять средних MSE при округлении до 0,001)"
    calibrated=HERE/"gate-calibration"
    original_gate=HERE/"single-rounding"
    if "calibrated_gate" in matrix and len(matrix["calibrated_gate"])==len(ARMS):
        pairs=[]
        unit_scales=[]
        for arm in ARMS:
            trial=calibrated/"fits"/f"calibrated_gate-{arm}-{SEEDS[0]}"
            old=original_gate/"fits"/f"single_rounding-{arm}-{SEEDS[0]}"
            unit_scales.append(json.loads((trial/"done.json").read_text())["selected_scale"]==1.)
            pairs.extend([(trial/"validation.csv",old/"validation.csv"),
                          (calibrated/"scores/calibrated_gate"/(arm+".csv"),
                           original_gate/"scores/single_rounding"/(arm+".csv"))])
        if all(unit_scales) and all(a.is_file() and b.is_file() and a.read_bytes()==b.read_bytes() for a,b in pairs):
            del matrix["calibrated_gate"]
            all_names["single_rounding"]+=" (дополнительный подбор множителя сохранил 1 во всех пяти вариантах)"
    order=sorted(matrix,key=lambda name:(matrix[name].get("full",float("inf")),all_names[name]))
    table=[]
    for name in order:
        v=matrix[name];cells=[]
        for t in ARMS:
            if t not in v:cells.append("—");continue
            val=num(v[t],3)
            if t!="rgb" and "rgb" in v:val+='<small>'+num(gain(v[t],v["rgb"]),3)+'%</small>'
            cells.append(val)
        table.append([all_names[name],*cells])
    from study_data import write_rows
    input_labels=("Картинка","Картинка + траектория камеры","Картинка + траектория камеры + команды",
                  "Картинка + траектория камеры + датчики","Картинка + траектория камеры + команды + датчики")
    exports=[]
    best_picture=min((value["rgb"],key) for key,value in matrix.items() if "rgb" in value)
    for name in order:
        scores=matrix[name]
        entry={"Надстройка DeepBlind":all_names[name],"Код":name}
        for arm,title in zip(ARMS,input_labels,strict=True):
            entry["MSE · "+title]=scores.get(arm,"")
        for before,after,title in (("rgb","full","Весь набор сверх картинки"),("rgb","path","Траектория сверх картинки"),
                ("path","path_commands","Команды сверх картинки и траектории"),("path_commands","full","Датчики сверх картинки, траектории и команд"),
                ("path_sensors","full","Команды сверх картинки, траектории и датчиков")):
            entry["Снижение MSE, % · "+title]=gain(scores[after],scores[before]) if before in scores and after in scores else ""
        entry["Снижение MSE, % · Полный вход сверх лучшей картинки в этой таблице"]=gain(scores["full"],best_picture[0]) if "full" in scores else ""
        entry["Лучшая надстройка по одной картинке в этой таблице"]=all_names[best_picture[1]]
        exports.append(entry)
    write_rows(HERE/"сравнение-надстроек-87-кадров.csv",exports)
    complete=[name for name in order if len(matrix[name])==len(ARMS)]
    conclusion=''
    if complete:
        best=min(complete,key=lambda a:matrix[a]["full"])
        most=max(complete,key=lambda a:gain(matrix[a]["full"],matrix[a]["rgb"]))
        conclusion='<p>Наименьшая MSE полной системы среди завершённых сравнений — '+num(matrix[best]["full"],3)+' у надстройки «'+all_names[best]+'». Наибольшее снижение MSE относительно своей RGB-версии — '+num(gain(matrix[most]["full"],matrix[most]["rgb"]),2)+'% у надстройки «'+all_names[most]+'».</p>'
    caption='<p>Один старт, одни и те же 87 сильных валидационных кадров из шести семейств. В ячейке указана MSE, под ней — снижение ошибки относительно картинки в этой же строке. Траектория во всех столбцах предсказана только по датчикам и совпадает для каждого кадра. Прямые датчики включают IMU, суставы, силы контакта и положения стоп. Тире означает, что измерение ещё идёт. Без дополнительной пометки использовано исходное обучение на 1200 шагов. Сравнение входов всегда сохраняет бюджет и данные обучения внутри строки.</p>'
    if complete:
        rgb_leader=min(complete,key=lambda a:matrix[a]["rgb"])
        conclusion+='<p>Наименьшая MSE по одной картинке среди этих строк — '+num(matrix[rgb_leader]["rgb"],3)+' у надстройки «'+all_names[rgb_leader]+'». Значения относятся к одному валидационному старту. Три последовательных снижения MSE ровно по 10% дают 27,1% от начальной MSE. Цель 30% по сильнейшей RGB-базе проверяется отдельно.</p>'
    if patch.is_file() and (HERE/"patch-prior/maneuvers-gains.csv").is_file():
        with (HERE/"patch-prior/maneuvers-gains.csv").open() as stream:
            patch_result=next(r for r in csv.DictReader(stream) if r["base"]=="rgb" and r["arm"]=="full")
        conclusion+='<p>Словарь мелких деталей на 1155 сильных кадрах отдельной валидации манёвров дал MSE '+num(float(patch_result["mse_base"]),2)+' с картинкой и '+num(float(patch_result["mse_new"]),2)+' с картинкой + траекторией камеры + командами + датчиками. Обучение локальной поправки на 12 отдельных семействах не перенесло выигрыш на эти манёвры. Подход основан на регрессии по примерам и локальных априорных моделях. <a href="https://www.cv-foundation.org/openaccess/content_iccv_2013/papers/Timofte_Anchored_Neighborhood_Regression_2013_ICCV_paper.pdf">Timofte et al., ICCV 2013</a>, <a href="https://cs.brown.edu/people/lbsun/GoodPriors2014/goodpriors2014eccv.html">Sun et al., ECCV 2014</a>.</p>'
    decision=HERE/"round3/search-decision.json"
    if decision.exists():
        observed=json.loads(decision.read_text())["measurements"]
        segments=[(min(r["increments"][i] for r in observed),max(r["increments"][i] for r in observed)) for i in range(3)]
        ranges=[num(lo,2)+"% до "+num(hi,2)+"%" for lo,hi in segments]
        conclusion+='<p>На первом старте у 20 механизмов второй серии траектория дала от '+ranges[0]+', прямые команды сверх картинки и траектории — от '+ranges[1]+', сырые датчики сверх картинки, команды и траектории — от '+ranges[2]+'. Эти диапазоны показывают разброс результатов между надстройками на валидации. Полная модель с наименьшей ошибкой, лучший RGB и модель с наибольшим минимальным выигрышем на трёх шагах номинированы для повторных обучений.</p>'
    diagnosis=HERE/"round4/launch-decision.json"
    if diagnosis.is_file():
        last=json.loads(diagnosis.read_text())
        counts=last["weakest_step_counts"]
        conclusion+='<p>Третья серия, 20 надстроек и по пять входов. Лучший полный вариант «'+THIRD_LABELS[last["strongest_previous_full"]]+'» дал '+num(last["gain_vs_best_rgb"],3)+'% относительно лучшей доступной RGB-модели на тех же 87 кадрах. Самой слабой ступенью стала траектория для '+str(counts['trajectory'])+' надстроек, прямые команды для '+str(counts['direct_command'])+', сырые датчики для '+str(counts['raw_sensors'])+'. Эти результаты определили очерёдность опытов четвёртой серии.</p>'
    from fourth_quantization_audit import build as precision_limits
    capacity=precision_limits()
    if capacity:
        count=sum(int(r['guarantees_same_integer_rgb']) for r in capacity)
        conclusion+=('<p>На последней контрольной точке у '+str(count)+' из '+str(len(capacity))+' завершённых обучений '
                     'четвёртой серии верхняя граница поправки была меньше половины уровня RGB8. В каждом таком варианте '
                     'все пиксели после округления совпадают с исходной RGB-основой при любых показаниях робота.</p>')
    rounding=HERE/"round4/output-precision/gains.csv"
    if rounding.is_file():
        with rounding.open() as stream:
            diagnostic={(r["split"],r["arm"],r["after_arm"],r["before"],r["after"]):r for r in csv.DictReader(stream)}
        for split,group in (("validation","валидационных кадрах манёвров"),("historical","кадрах исторической валидации")):
            key=(split,"full","full","rounded_first","rounded_last")
            if key in diagnostic:
                row=diagnostic[key]
                conclusion+=('<p>У первой надстройки четвёртой серии после 1600 шагов с полным входом максимальная '
                             'допустимая поправка была '+num(float(row["bound_rgb8"]),3)+' уровня RGB8 при шаге округления 1. '
                             'При округлённой RGB-основе все каналы сохраняли исходное значение. '
                             'Добавление той же поправки перед выходным округлением изменило MSE с '+num(float(row["mse_base"]),4)
                             +' до '+num(float(row["mse_new"]),4)+' на '+row["frames"]+' '+group+'.</p>')
                break
    retrained=HERE/"single-rounding/validation-gains.csv"
    if retrained.is_file():
        with retrained.open() as stream:
            gains={(r["comparison"],r["before"],r["after"]):r for r in csv.DictReader(stream)}
        conclusion+=('<p>После отдельного обучения с одним выходным округлением у модели с полным входом MSE на 1155 сильных '
                     'валидационных кадрах снизилась на '+percent_interval(gains["rounding","full","full"])+
                     ' относительно прежнего способа округления. При одном округлении картинка + траектория камеры + '
                     'команды + сырые датчики дали '+percent_interval(gains["signals","rgb","full"])+
                     ' снижения MSE сверх картинки. Исходная точность округления скрывала поправки, но выигрыш новых входов '
                     'в этой надстройке остался близким к нулю.</p>')
    initial=HERE/"gate-initialization/initial-gradients.csv"
    if initial.is_file():
        with initial.open() as stream:
            gradients={(r["initialization"],r["output"]):float(r["weight_gradient_norm"]) for r in csv.DictReader(stream)}
        conclusion+=('<p>На одной и той же учебной пачке у исходной надстройки начальный градиент выходных свёрток '
                     'для картинки, датчиков и команд был нулевым. При единичном начальном множителе и нулевых выходных '
                     'свёртках первая картинка и число параметров совпали. Нормы градиента трёх выходов составили '+
                     ', '.join(num(gradients["unit_global",g],4) for g in ("visual","sensors","commands"))+'.</p>')
        for folder,comp,change in (("gate-calibration","scale","Подбор одного множителя на замороженных весах"),
                                   ("gate-initialization","initialization","Обучение с ненулевым начальным множителем")):
            file=HERE/folder/"validation-gains.csv"
            if not file.is_file():
                continue
            with file.open() as stream:
                modes={(r["comparison"],r["before"],r["after"]):r for r in csv.DictReader(stream)}
            if (comp,"full","full") in modes:
                conclusion+=('<p>'+change+' при прежнем полном входе дал изменение MSE '+
                             percent_interval(modes[comp,"full","full"])+
                             ' (положительное число означает улучшение). При одинаковой процедуре для всех входов '
                             'полный набор сигналов сверх картинки дал '+percent_interval(modes["signals","rgb","full"])+
                             ' на 1155 сильных валидационных кадрах.</p>')
    alternative=HERE/"round4/rgb-controls/latent-rgb.json"
    if alternative.is_file():
        c=json.loads(alternative.read_text())
        previous=json.loads((HERE/"conditioned-candidates/repetition/weights.json").read_text())
        n=previous["architecture"]
        average=statistics.mean(v[n] for v in previous["validation_rgb"].values())
        conclusion+='<p>На тех же 87 кадрах после трёх обучений модель, восстанавливающая центр выдержки по одной картинке, получила MSE '+num(c["mean_mse"],3)+', а генератор вариантов детали с входом «картинка» — '+num(average,3)+'. Обе входят в выбор RGB-базы для следующей независимой проверки.</p>'
    stability=HERE/"round2/rgb-selection/selection-stability.json"
    if stability.is_file():
        st=json.loads(stability.read_text())
        conclusion+='<p>При исключении по одному из шести семейств победитель валидации менялся. Для полного входа исходная надстройка сохранила первое место в '+str(st["full"]["same"])+' из шести сравнений, для картинки — в '+str(st["expanded_rgb"]["same"])+' из шести.</p>'
    sheet("Какая надстройка лучше использует дополнительные входы?",caption+'<div class="catalog">'+tab(head,table)+'</div><div class="catalog-notes">'+conclusion+'</div>')
    diagnostics=[]
    for a in ("consistency","inverse"):
        rows=list(csv.DictReader((HERE/"diagnostics"/(a+"-validation.csv")).open()))
        g=collections.defaultdict(lambda:collections.defaultdict(list))
        for r in rows:g[r["condition"]][r["family"]].append(float(r["mse"]))
        m={k:statistics.mean(statistics.mean(v) for v in f.values()) for k,f in g.items()}
        diagnostics.append(["Повторное размытие" if a=="consistency" else "Фильтрация на трёх глубинах",*[num(m[k],3) for k in ("native","donor_path","donor_commands_direct","donor_sensors_direct","time_reversed_sensors_commands")]])
    body=tab(["Прежний DeepBlind, все входы","Правильные входы","Чужая траектория","Чужие команды напрямую","Чужие датчики напрямую","Обратный порядок истории датчиков и команд"],diagnostics)
    body+='<p>При фиксированных весах подмена траектории другим семейством с похожей силой движения ухудшила MSE примерно на 8–9%. Прямые подмены меняли её менее чем на 0,06%. Донор подбирался по силе движения. Этот валидационный опыт локализует чувствительность прежней сети и не оценивает выигрыш относительно RGB.</p>'
    body+='<p>Регрессия по истории датчиков, обученная на 6976 кадрах и оценённая на 288 валидационных, предсказала 12 целевых суставных углов с R² от 0,82 до 0,98 относительно средних значений обучения. Для угловой команды корпуса R² составил 0,90, для двух поступательных компонент — −0,06 и −14,87. Дублирование команды измерениями зависит от её типа.</p>'
    sheet("Что ограничивало прежние две надстройки?",body)
    probe=HERE/"diagnostics/geometry-residual.json"
    if probe.exists():
        values=json.loads(probe.read_text())["means"]
        rows=[]
        for key,description in (("sensor_prediction","По датчикам"),("command_prediction","По датчикам и командам"),("true_five_nodes","Пять истинных поз симулятора")):
            rows.append([description,num(values["clean_exposure_mse"][key],3),num(values["restored_mse"][key],3)])
        sheet("Если точнее описать движение, улучшится ли готовый кадр?",'<p>87 сильных кадров прежней валидации. Для каждого фиксируем сцену, центральную позу и выдержку. Слева оцениваем точность воспроизведения смаза в симуляторе. Справа прежний DeepBlind с надстройкой «Повторное размытие» получает ту же исходную картинку и указанную траекторию. Все веса фиксированы, прямые датчики и команды выключены.</p>'+tab(["Источник траектории","MSE моделируемой экспозиции относительно точного чистого смаза","MSE восстановленной картинки относительно резкого эталона"],rows)+
             '<p>При добавлении команд в предсказатель ошибка воспроизведения смаза снизилась с 1,678 до 1,501. Та же замена изменила MSE готового кадра с 84,413 до 84,409. Даже пять истинных поз снизили её лишь до 84,377. Дальнейший поиск проверяет, как использовать сведения о движении при восстановлении потерянных деталей.</p>')
    oracle=HERE/"diagnostics/trained-oracle.json"
    if oracle.exists():
        r=json.loads(oracle.read_text())["mse"]
        rows=[]
        for k,inputs,source in (("only_rgb","Картинка","—"),("sensor_path","Картинка + траектория камеры","По датчикам"),
                 ("true_path","Картинка + траектория камеры","Истинные позы симулятора")):
            rows.append([inputs,source,num(r[k],3),num(gain(r[k],r["only_rgb"]),2)+"%"])
        sheet("Какой выигрыш дала бы истинная траектория после дообучения?",'<p>Отдельные обучения одной надстройки DeepBlind с предсказанием глубины, одинаковые исходные веса, кадры, бюджет и первый seed. Каждая версия видит тот же вид траектории в обучении и на валидации. Прямые команды и сырые датчики выключены во всех строках.</p>'+
              tab(["Прямые входы","Источник при обучении и оценке","MSE ↓","Снижение относительно картинки"],rows)+
              '<p>На 87 сильных валидационных кадрах замена предсказанной траектории истинной дала дополнительно '+num(gain(r["true_path"],r["sensor_path"]),2)+'%. Это диагностическая оценка с привилегированным движением в данной архитектуре.</p>')
    comparison=HERE/"calibration/validation-mse.csv"
    if comparison.exists():
        with comparison.open() as f:raw=list(csv.DictReader(f))
        index={(r["arch"],r["validation"],r["arm"],r["training"]):float(r["mse"]) for r in raw}
        table=[]
        for arch in sorted({r["arch"] for r in raw}):
            for split in ("historical","maneuvers"):
                cells=[]
                for arm in ARMS:
                    old=index[arch,split,arm,"round2"];new=index[arch,split,arm,"calibration"]
                    cells.append(num(old,2)+' → '+num(new,2)+'<small>'+num(gain(new,old),2)+'%</small>')
                table.append([all_names[arch]+'<small>'+("Прежняя валидация" if split=="historical" else "Новые валидационные манёвры")+'</small>',*cells])
        sheet("Что меняет добавление резких манёвров в обучение?",'<p>Слева в ячейке MSE при прежнем обучающем наборе, справа — при добавлении 12 новых семейств манёвров. Сравнение внутри ячейки сохраняет архитектуру, прямые входы и 1200 шагов. В обеих тренировках веса выбирались по одним и тем же 87 сильным кадрам прежней валидации.</p>'+tab(head,table)+
              '<p>Вторая строка каждой надстройки показывает перенос на новые манёвры из шести дополнительных валидационных семейств. Результаты этого опыта используются для планирования следующего обучения.</p>')
    related=list(csv.DictReader((HERE/"related-work.tsv").open(),delimiter="\t"))
    sheet("Что уже делали с данными датчиков и управляющими командами?",''.join('<p><b>'+linked(r['url'],r['paper'])+'</b><br>'+esc(r['compared_inputs'])+'. '+esc(r['distinction'])+'</p>' for r in related))
    visual=HERE/"diagnostics/visual-motion.json"
    if visual.exists():
        values=json.loads(visual.read_text())["means"]
        rows=[]
        for key,name in (("image_spectrum","Картинка"),("image_spectrum_commands","Картинка + команды"),("image_spectrum_sensors","Картинка + датчики"),
                         ("image_spectrum_commands_sensors","Картинка + команды + датчики"),("native_sensor_prediction","Штатный предсказатель по датчикам")):
            rows.append([name,num(values["projection_mse"][key]**.5,3),num(values["restored_mse"][key],3)])
        sheet("Сколько движения можно восстановить по самой картинке?",'<p>В этом опыте меняем входы предсказателя траектории. Деблюрер во всех строках один — прежний DeepBlind с повторным размытием. Ему напрямую передаются только картинка и предсказанная траектория камеры. Первые четыре предсказателя обучены одним алгоритмом на пространственных спектрах картинки и указанных сигналах. Последняя строка показывает штатную сеть с гироскопическим интегрированием.</p>'+
              tab(["Входы предсказателя траектории","Ошибка следа, RMS пикселя","MSE готовой картинки"],rows)+
              '<p>87 сильных валидационных кадров. Ошибка следа учитывает, что пройденный в обратном порядке путь даёт тот же смаз при равномерной выдержке. Добавление измерений к простому визуальному предсказателю улучшило восстановление. Это проверка конкретного визуального метода, предел для сети по картинке остаётся неизвестным.</p>')
    shift=HERE/"diagnostics/domain-shift.csv"
    if shift.exists():
        with shift.open() as f:sample={r["split"]:r for r in csv.DictReader(f)}
        names={"historical":"Исходная валидация","maneuvers":"Дополнительные валидационные манёвры","primary":"Первый независимый тест"}
        table=[]
        for key in names:
            r=sample[key]
            table.append([names[key],r["frames"],r["families"],num(float(r["trace_px"]),2),num(float(r["neighbor_contrast"]),2),num(float(r["raw_mse"]),2),num(float(r["rgb_mse"]),2)])
        sheet("Почему абсолютная MSE меняется между наборами маршрутов?",'<p>Во всех строках сохранены только сильные кадры. Один и тот же DeepBlind с взаимной коррекцией признаков, один старт, одни веса и вход только картинка. Контраст — средний квадрат разности соседних пикселей резкого эталона по горизонтали и вертикали. Этот показатель используется только для описания выборки.</p>'+tab(["Выборка","Кадры","Семейства","Средняя длина следа, пикс.","Контраст соседних пикселей","MSE смазанного кадра","MSE после RGB-деблюрера"],table)+'<p>Даже при фиксированных весах ошибка RGB-модели на новых основных маршрутах отличается от прежней валидации. При близкой средней длине следа на первом независимом тесте ниже контраст эталонных изображений и MSE самого смазанного кадра. На резких дополнительных манёврах средний след длиннее и исходная ошибка выше.</p>')
    confidence=HERE/"diagnostics/source-weights.json"
    if confidence.is_file():
        c=json.loads(confidence.read_text());v=c["results"]
        sheet("Дало ли адаптивное доверие выигрыш при штатных датчиках?",'<p>87 сильных валидационных кадров, один старт. DeepBlind с выбором источника по каналам получает картинку, траекторию по датчикам, команды и сырые датчики. Веса сети фиксированы. При подстановке средних весов источников с обучения MSE изменилась с '+num(v["native"]["mse"],6)+' до '+num(v["training_mean_logits"]["mse"],6)+'. Снижение MSE составило '+num(v["training_mean_logits"]["gain"],5)+'% ['+num(v["training_mean_logits"]["low"],5)+'%; '+num(v["training_mean_logits"]["high"],5)+'%]. На этой валидации эффект изменения доверия от кадра к кадру не удалось отличить от нуля.</p>')
    repeated=HERE/"diagnostics/repeated-exposure.json"
    if repeated.is_file():
        d=json.loads(repeated.read_text());labels=["Смазанный кадр без восстановления","Картинка","Картинка + траектория камеры","Картинка + траектория камеры + команды","Картинка + траектория камеры + датчики","Картинка + траектория камеры + команды + датчики"]
        table=[]
        for k,title in zip(("observed",*ARMS),labels):
            r=d["inputs"][k];table.append([title,num(r["mse"],3),num(r["persistent"],3),num(r["noise_variance"],3),num(r["variance_share_percent"],2)+"%"])
        r=d["inputs"]["full"]
        sheet("Какая часть ошибки меняется при повторении той же экспозиции?",'<p>На 87 сильных валидационных кадрах зафиксированы сцена, свет, движения камеры, показания и команды. Для каждого кадра воспроизведено восемь независимых реализаций фотонного шума и шума считывания. Исходный кадр воспроизведён побитно. Все восстановленные строки — DeepBlind с двумя решениями обратной задачи, первый seed, траектория по датчикам.</p>'+tab(["Прямые входы","Средняя MSE ↓","Устойчивая ошибка","Дисперсия из-за шума","Доля дисперсии"],table)+'<p>Для полной системы изменчивость выходного кадра при повторном снимке объясняет '+num(r["variance_share_percent"],2)+'% ошибки этой модели. Устойчивая часть включает смаз, потерю деталей и систематические ошибки восстановления.</p>')
    def experiment_ci(r):
        interval=(" ["+num(float(r["low"]),3)+"%; "+num(float(r["high"]),3)+"%]") if r["low"] else ""
        return num(float(r["gain"]),3)+"%"+interval
    optical_section(sheet,"validation",lambda n:names2.get(n,n),tab,experiment_ci,num)
    appearance_section(sheet,tab,experiment_ci,num)
    series_sources=[(1,HERE/"literature.tsv"),(2,HERE/"round2/literature.tsv")]
    if any((HERE/"round3/fits").glob("*/done.json")):series_sources.append((3,HERE/"round3/literature.tsv"))
    if (HERE/"round4/series-design.json").is_file():series_sources.append((4,HERE/"round4/literature.tsv"))
    for series,path in series_sources:
        papers=list(csv.DictReader(path.open(),delimiter="\t"))
        for begin in range(0,len(papers),5):
            part=papers[begin:begin+5]
            sheet("Источники механизмов для серии "+str(series),''.join('<p><b>'+linked(r['source'],r['paper'])+'</b><br>'+esc(r['task_and_control'].rstrip('. '))+'. '+esc(r['observed'].rstrip('. '))+'. '+esc(r['adaptation'].rstrip('. '))+'.</p>' for r in part))
    output=HERE/"progress.html"
    output.write_text('<!doctype html><meta charset="utf-8"><title>DeepBlind и сигналы Go2</title><style>@page{size:A4 landscape;margin:15mm}body{font:15px Arial,sans-serif;color:#142d32}section{break-before:page}section:first-child{break-before:auto}h1{font-size:25px}table{width:100%;border-collapse:collapse;font-size:13px;font-variant-numeric:tabular-nums}th,td{padding:7px;border:1px solid #bdc9cb;text-align:left}thead{display:table-header-group}tr{break-inside:avoid}th{background:#e2eeee}.catalog th,.catalog td{padding:3px 6px;font-size:12px}.catalog-notes p{margin:6px 0;line-height:1.28}.groups td,.groups th{padding:4px;font-size:12px}small{display:block;color:#365767}p{line-height:1.45}a{color:#145c63}</style>'+''.join(sheets))
    with tempfile.TemporaryDirectory() as tmp:
        dest=HERE/"progress.partial.pdf"
        subprocess.run(["google-chrome","--headless=new","--no-sandbox","--disable-gpu","--disable-dev-shm-usage","--no-pdf-header-footer","--user-data-dir="+tmp,"--print-to-pdf="+str(dest),output.as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
        dest.replace(HERE/"progress.pdf")
if __name__=="__main__":main()
