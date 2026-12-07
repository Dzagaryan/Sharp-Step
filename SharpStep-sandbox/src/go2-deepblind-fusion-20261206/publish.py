"""Generate the progressively updated PDF, using verified held-out results when available."""
import csv
import fcntl
import html
import json
import statistics
import shutil
import subprocess
import tempfile
from pathlib import Path
from study_data import HERE
from interim_report import LABELS, num, main as progress, tab
from screen import SEEDS
from mechanism_report import visibility_section, terrain_section, distance_section, sampling_section, ground_section, geometry_section, budget_section, patch_section, ambiguity_section
from response_report import innovation_section, verify_transfer_numbers, crossed_section, paired_training_section, paired_component_section, command_system_contrast, paired_plan_section, sensor_section, convergence_section, confidence_section
from report_additions import display, rare_section, switch_section, optical_section, legacy_section

LABELS.update(dict(control="Условная копия RGB-слоёв",film="Масштабирование и сдвиг каналов",prompt="Пространственные шаблоны",
    propagation="Нелокальное распространение",guided_filter="Направляемая линейная фильтрация",usr="Два решения обратной задачи",
    bottleneck="Три общих вектора для обмена",embrace="Выбор источника по каналам",bilinear="Билинейное произведение",degradation="Карта ядра смаза",
    depth="Глубина по картинке",wavelet="Три полосы Хаара",steer="Выборка вдоль следа и по нормали",shutter="Веса временных узлов",
    innovation="Остаток команды",kinematics="Кинематика опоры",asynchronous="Обновление по возрасту пакета",poisson="Мультипликативное восстановление",
    alignment="Сопоставление изображения с сигналом",teacher="Целевая поправка к резкому эталону"))
ARMS={"rgb":"Картинка","path":"Картинка + траектория камеры","path_commands":"Картинка + траектория камеры + команды",
      "path_sensors":"Картинка + траектория камеры + датчики","full":"Картинка + траектория камеры + команды + датчики"}
GROUPS={"strong":"Сильное движение","quiet":"Спокойные кадры","all":"Весь поток","return_path":"Сильный смаз с возвратом камеры",
        "cmd_response":"Смена команды и отклик камеры","cmd_near_contact":"Смена команды у контакта","impact":"Удар стопы",
        "support_change":"Смена опоры","joint_gap":"Расхождение углов суставов",
        "strong_cmd_response":"Сильное движение со сменой команды и откликом","strong_cmd_near_contact":"Сильное движение со сменой команды у контакта"}
def rows(p):
    with p.open() as f:return list(csv.DictReader(f))
def f(r,k,n=2):return num(float(r[k]),n)
def ci(r):
    def effect(key):
        value=float(r[key])
        if abs(value)<.0000005:return num(0.,3)
        digits=3
        while digits<6 and round(value,digits)==0:digits+=1
        return num(value,digits)
    if r['low']=='' or int(r.get('families',2))<2:return effect('gain')+'% (1 семейство, ДИ не оценён)'
    return effect('gain')+'% ['+effect('low')+'; '+effect('high')+']'
def label(a):return display(a,LABELS)
def main():
    from signal_interaction import build as build_interactions,paragraph as interaction_paragraph
    build_interactions()
    from command_event_contrast import build as build_event_contrasts, paragraph as command_events
    build_event_contrasts()
    from detail_cohorts import build as detail_events
    detail_events()
    from model_index import build as build_index
    from terrain_comparison import inventory,compare_cohort
    terrain_records=inventory()
    for stage in (1,2,3):
        terrain_folder=HERE/("confirmation" if stage==1 else f"round{stage}/prospective-{stage}")
        target=HERE/"terrain-comparison"/f"prospective-{stage}-gains.csv"
        if (terrain_folder/"gains.csv").is_file() and not target.is_file():compare_cohort(stage,terrain_records)
        limit=HERE/"frame-selection-limit"/f"prospective-{stage}-gains.csv"
        if (terrain_folder/"gains.csv").is_file() and not limit.is_file():
            from frame_selection_limit import evaluate as profile_selector
            profile_selector(stage)
    floor=HERE/"ground-plane"
    if (HERE/"ground-regions/contributions.csv").is_file() and not (HERE/"ground-regions/learned-error-budget.csv").is_file():
        from ground_error_budget import frozen_predictions, learned_predictions
        learned_predictions(frozen_predictions())
    scope=floor/"parallax-gains.csv"
    available=[p for p in (floor/"restored-frames.csv",HERE/"ground-optics/validation-gains.csv") if p.is_file()]
    if (floor/"development_validation-parallax.csv").is_file() and (not scope.is_file() or any(p.stat().st_mtime>scope.stat().st_mtime for p in available)):
        from ground_subgroup import evaluate as floor_parallax_effects
        floor_parallax_effects()
    from exterior_check import verify as verify_exterior
    verify_exterior()
    verify_transfer_numbers()
    build_index(LABELS,ARMS)
    progress()
    candidates=[(HERE/"confirmation",HERE/"freeze.json","Первая серия, новые маршруты"),
                (HERE/"round2/prospective-2",HERE/"round2/freeze.json","Вторая серия, новые маршруты"),
                (HERE/"round2/maneuvers",HERE/"round2/freeze.json","Вторая серия, резкие манёвры"),
                (HERE/"round3/prospective-3",HERE/"round3/freeze.json","Третья серия, новые маршруты"),
                (HERE/"round4/prospective-4",HERE/"round4/freeze.json","Четвёртая серия, новые маршруты")]
    known=[t for t in candidates if (t[0]/"gains.csv").exists()]
    base=(HERE/"progress.html").read_text();prefix=base[:base.index('<section>')]
    sheets=[]
    def sheet(title,body):sheets.append('<section><h1>'+title+'</h1>'+body+'</section>')
    def add_cohort(root,fp,name):
        lock=json.loads(fp.read_text());a=lock["selected"]["full"]
        gain=rows(root/"gains.csv");metrics=rows(root/"metrics.csv");counts={r["group"]:r for r in rows(root/"groups.csv")}
        by={(r["group"],r["comparison"]):r for r in gain if r["arch"]==a and r["comparison"]!="intervention_vs_native"}
        comp=[("all_vs_best_rgb","Все входы сверх сильнейшего RGB",30),("all_matched","Все входы сверх RGB той же архитектуры",None),
              ("trajectory","Траектория сверх картинки",10),("commands_after_trajectory","Команды сверх картинки и траектории",10),
              ("sensors_after_commands","Датчики сверх картинки, траектории и команд",10),("commands_after_sensors","Команды сверх картинки, траектории и сырых датчиков",None)]
        if ("strong","command_path_retrained") in by:
            comp.append(("command_path_retrained","Команды дополнительно в предсказателе траектории при всех прямых входах",None))
        n=counts["strong"]
        body=(f'<p><b>{name}.</b> {n["frames"]} кадров с сильным движением, {n["routes"]} маршрутов, '
              f'{n["families"]} независимых семейств. Съёмка Go2 смоделирована. '
              'На выходе всегда один резкий RGB-кадр 384 × 216 после выдержки 20 мс.</p>'
              '<p>По валидации для полного входа выбрана надстройка «'+label(a)+'». '
              'Сильнейшая модель с входом «картинка» — «'+label(lock["baseline_rgb"])+'». '
              'Кроме сравнения с ней, таблица показывает добавление каждого входа в одной и той же надстройке. '
              'Траекторию предсказывает по датчикам отдельная сеть.</p>')
        audit=root/"initialization-summary.csv"
        if not audit.exists():
            from initialization_audit import run as audit_starts
            cohort="prospective-1" if root.name=="confirmation" else root.name
            audit_starts(root,HERE/"groups"/(("maneuvers-targeted" if cohort=="maneuvers" else cohort)+".csv"))
        starts={r["contrast"]:r for r in rows(audit) if r["arch"]==a}
        primary=starts["all_vs_best_rgb"]
        from baseline_accounting import account,explanation
        accounting_group="maneuvers-targeted" if root.name=="maneuvers" else "prospective-1" if root.name=="confirmation" else root.name
        accounting=account(root,HERE/"groups"/(accounting_group+".csv"),a,lock,
                           [r for r in gain if r["group"]=="strong" and r["condition"]=="native"])
        lines=[]
        thresholds=[]
        for key,description,target in comp:
            row=by["strong",key]
            if key=="all_matched" and a==lock["baseline_rgb"]:continue
            before=ARMS[row["reference_arm"]]
            after=ARMS.get(row["arm"],ARMS["full"])
            if key=="all_vs_best_rgb":before+=" (сильнейшая по валидации)"
            if key=="all_matched":before+=" (та же надстройка)"
            if key=="command_path_retrained":
                before+="<br><small>Траектория по датчикам</small>"
                after+="<br><small>Траектория по датчикам и командам</small>"
            lines.append([before,after,f(row,"mse_ref",3)+" → "+f(row,"mse_new",3),ci(row),starts[key]["positive_seeds"]+" из 3"])
            if target:
                thresholds.append((description,target,float(row["gain"])>=target,float(row["low"])>target))
        if any(met or above for _,_,met,above in thresholds):
            threshold_note=" ".join(
                f'{description} (цель {target}%) — оценка порог {"достигла" if met else "не достигла"}, '
                f'нижняя граница {"выше" if above else "не выше"} порога.'
                for description,target,met,above in thresholds)
        else:
            threshold_note=("Общий выигрыш не достиг 30%, и ни один из трёх последовательных вкладов "
                            "не достиг 10%. Нижние границы интервалов также ниже этих порогов.")
        spread=('<p><b>'+threshold_note+'</b></p>'
                '<p>Положительное снижение MSE означает улучшение. 95%-й интервал учитывает независимые '
                'семейства маршрутов, ошибки трёх обучений усреднены. При повторной выборке и семейств, и обучений '
                'интервал общего выигрыша составляет ['+num(float(primary["crossed_low"]),3)+'%; '+
                num(float(primary["crossed_high"]),3)+'%].</p>')
        from raw_sensor_contrasts import estimate as raw_sensors
        without_command=raw_sensors(root,HERE/"groups"/(accounting_group+".csv"),lock,a)
        if without_command:
            spread+=('<p>Без команд полная сенсорная версия «картинка + траектория камеры + сырые датчики» '
                     'дала '+ci(without_command['rgb'])+' относительно картинки. Вклад самих сырых датчиков '
                     'при уже переданной траектории составил '+ci(without_command['path'])+'.</p>')
        spread+=explanation(accounting,num)
        extra=command_system_contrast(root,a,lock["baseline_rgb"])
        if extra:
            spread+='<p>Если команду получает также предсказатель траектории, полная модель относительно сильнейшей модели по картинке даёт '+ci(extra)+'.</p>'
        within=lock.get("within_budget_rgb")
        if within and within!=lock["baseline_rgb"]:
            matched=command_system_contrast(root,a,within,"full","all-vs-within-budget-rgb.csv")
            if within!=a:
                spread+='<p>При исходном бюджете обучения RGB-победителем была модель «'+label(within)+'». Относительно неё полная модель дала '+ci(matched)+'.</p>'
        sheet("Сколько дали траектория, команды и датчики?",body+tab(
            ["Прямые входы деблюрера до","Прямые входы деблюрера после","MSE до → после ↓",
             "Снижение MSE [95% ДИ]","Обучений с выигрышем"],lines)+spread)
        lines=[]
        systems=[(a,t) for t in ARMS]
        systems.insert(0,(lock["baseline_rgb"],"rgb"))
        if lock.get("within_budget_rgb"):systems.append((lock["within_budget_rgb"],"rgb"))
        balanced=lock["selected"]["balanced"]
        if balanced!=a:
            systems.extend((balanced,t) for t in ARMS)
        for candidate in dict.fromkeys((a,balanced)):
            systems.append((candidate,"full_command_path"))
        for model in lock.get("additional_all_arms",[]):systems.extend((model,t) for t in ARMS)
        if lock.get("previous_winner"):systems.append((lock["previous_winner"],"full"))
        native={(r["arch"],r["arm"]):r for r in metrics if r["group"]=="strong" and r["condition"]=="native"}
        systems=[key for key in dict.fromkeys(systems) if key in native]
        def listing(model,t):
            arm="full" if t=="full_command_path" else t
            path=("По датчикам и командам" if t=="full_command_path" else "По датчикам") if t!="rgb" else "—"
            return label(model),ARMS[arm],path
        stage=int(root.name.split("-")[-1]) if root.name.startswith("prospective-") else (1 if root.name=="confirmation" else 2)
        timing_path=HERE/"latency"/("series-"+str(stage))/"summary.csv"
        timings={(r["arch"],r["arm"]):r for r in rows(timing_path)} if timing_path.exists() else {}
        timed=all(key in timings for key in systems)
        for model,t in systems:
            r=native[model,t]
            profiles=[json.loads((root/f"{model}-{t}-{seed}/profile.json").read_text()) for seed in SEEDS]
            elapsed=(f(timings[model,t],"median_ms",1)+" / "+f(timings[model,t],"p95_ms",1)) if timed else num(statistics.median(p["ms"] for p in profiles),1)
            total=profiles[0]["parameters"]+(158910 if t!="rgb" else 0)
            lines.append([*listing(model,t),f(r,"mse",3),f(r,"psnr"),f(r,"ssim",4),num(total/1e6,3),elapsed])
        winner=min(systems,key=lambda key:float(native[key]["mse"]))
        wname,winp,wpath=listing(*winner)
        choice='<p>Наименьшая наблюдаемая MSE среди показанных систем — '+f(native[winner],"mse",3)+' у надстройки «'+wname+'», входы «'+winp+'»'+(', источник траектории — '+wpath.lower() if wpath!="—" else '')+'. Выбор моделей для проверки выполнен заранее по валидации.</p>'
        extra_file=root/"additional-signal-gains.csv"
        if extra_file.is_file() and lock["baseline_rgb"] not in (a,balanced):
            v={(r["base"],r["arm"]):r for r in rows(extra_file) if r["group"]=="strong" and r["arch"]==lock["baseline_rgb"]}
            if v:
                choice+='<p>При сохранении надстройки сильнейшей выбранной RGB-модели «'+label(lock["baseline_rgb"])+'» вклад траектории сверх картинки равен '+ci(v["rgb","path"])+', команд сверх картинки и траектории — '+ci(v["path","path_commands"])+', датчиков сверх картинки, траектории и команд — '+ci(v["path_commands","full"])+'. Полная версия против картинки в этой архитектуре дала '+ci(v["rgb","full"])+'.</p>'
        timing_note=("Время полного рабочего вызова измерено от картинки и пакетов в памяти до возврата готового резкого RGB8 в память, включая прогноз траектории. Для каждой системы 42 вызова в перемешанном порядке на тех же кадрах, один старт весов. Первая цифра — медиана, вторая — 95-й процентиль." if timed else
                     "Время — медиана CUDA-вызова деблюрера на одном полном кадре с готовыми входами.")
        sheet("Каково качество полного кадра у сравниваемых моделей?",'<p>'+name+'. Выход — резкий RGB8 целиком. В строках «по датчикам» траектория одинакова для каждого кадра. Параметры охватывают весь рабочий пайплайн, включая 158 910 параметров предсказателя при наличии траектории. '+timing_note+' На ПК одновременно работали другие GPU-процессы.</p>'+
              tab(["Надстройка DeepBlind","Прямые входы","Источник траектории","MSE ↓","PSNR ↑, дБ","SSIM ↑","Млн параметров всего","Весь пайплайн, мс" if timed else "Деблюрер, мс"],lines)+choice)
        if balanced!=a:
            measured={r["comparison"]:r for r in gain if r["arch"]==balanced and r["group"]=="strong" and r["comparison"]!="intervention_vs_native"}
            scores=[]
            for key,description,target in comp:
                if key not in measured:continue
                rr=measured[key]
                scores.append([description,ci(rr),str(target)+"%" if target else "—",
                               "Да" if target and float(rr["gain"])>=target else "Нет" if target else "—",
                               "Да" if target and float(rr["low"])>target else "Нет" if target else "—"])
            sheet("Выполнил ли пороги финалист, выбранный по вкладу каждого входа?",
                  '<p>'+name+'. Во втором правиле отбора учитывается наименьший выигрыш среди трёх добавлений по очереди. На валидации выбрана надстройка «'+label(balanced)+'». В основных сравнениях все варианты получают одну траекторию по датчикам.</p>'+
                  tab(["Сравнение","Снижение MSE [95% ДИ]","Порог","Оценка достигла порога","Нижняя граница выше порога"],scores)+
                  '<p>Самый малый из трёх последовательных эффектов на сильных кадрах составил '+num(min(float(measured[k]["gain"]) for k in ("trajectory","commands_after_trajectory","sensors_after_commands")),3)+'%.</p>')
        group_rows=[]
        for group,desc in GROUPS.items():
            if group=="strong":continue
            n=counts[group]
            group_rows.append([desc,n["frames"],n["routes"],n["families"],*[ci(by[group,k]) if (group,k) in by else "Нет кадров" for k in ("trajectory","commands_after_trajectory","sensors_after_commands","commands_after_sensors")]])
        interaction=interaction_paragraph(stage,a,num) if root.name!="maneuvers" else ""
        if root.name!="maneuvers":
            def event_number(value,digits):
                return num(value,5 if 0<abs(value)<.0005 else digits)
            note=command_events(stage,event_number)
            if note:
                source=HERE/"command-events"/f"series-{stage}/retrained/events.csv"
                near=next(r for r in rows(source) if r["event"]=="cmd_near_contact")
                note=note.removesuffix("</p>")+" При повторной выборке семейств и стартов ДИ разности равен ["+event_number(float(near["crossed_low_pp"]),3)+"; "+event_number(float(near["crossed_high_pp"]),3)+"] п. п.</p>"
                interaction+=note
        if interaction and stage<3:interaction=interaction.replace("<p>","<p>Дополнительный ретроспективный расчёт. ",1)
        sheet("В каких условиях помогает каждый вход?",'<p>'+name+'. Все сравнения в пределах надстройки «'+label(a)+'». Изменяется один прямой вход, остальные совпадают.</p><div class="groups">'+
              tab(["Условия","Кадры","Маршруты","Семейства","Добавление траектории к картинке","Добавление команд к картинке и траектории","Датчики поверх картинки, траектории и команд","Команды поверх картинки, траектории и датчиков"],group_rows)+
              '</div><p>Прямые команды при уже подключённых датчиках изменили MSE на '+ci(by["strong","commands_after_sensors"])+' при сильном движении и на '+ci(by["quiet","commands_after_sensors"])+' на спокойных кадрах.</p>'+interaction)
        desc={"no_body":"Маскирование задания скорости корпуса","no_joint_targets":"Маскирование целевых углов суставов","no_plan":"Маскирование пакета плана","late_plan":"Тот же план доставлен на 250 мс позже","donor_path":"Чужая траектория похожей силы","donor_command":"Команды другого маршрута похожей амплитуды","no_commands":"Маскирование всех прямых команд","no_sensors":"Маскирование прямых датчиков","no_trajectory":"Маскирование траектории","commands_in_predictor":"Команды дополнительно переданы предсказателю траектории"}
        rr=[r for r in gain if r["arch"]==a and r["group"]=="strong" and r["comparison"]=="intervention_vs_native"]
        if rr:
            indexed={r["condition"]:r for r in rr}
            ordered=("no_trajectory","donor_path","no_sensors","no_commands","donor_command","no_body","no_joint_targets","no_plan","late_plan","commands_in_predictor")
            rr=[indexed[k] for k in ordered if k in indexed]
            effect=""
            if all(k in indexed for k in ("no_trajectory","no_sensors","no_commands")):
                effect='<p>При отключении траектории MSE меняется с '+f(indexed["no_trajectory"],"mse_ref",3)+' до '+f(indexed["no_trajectory"],"mse_new",3)+'. При отключении только сырых датчиков — до '+f(indexed["no_sensors"],"mse_new",3)+', при отключении только прямых команд — до '+f(indexed["no_commands"],"mse_new",3)+'. В последних двух опытах деблюрер по-прежнему получает траекторию по датчикам.</p>'
            sheet("Имеет ли значение правильный сигнал этого кадра?",'<p>'+name+'. Полная модель «'+label(a)+'» получила картинку + траекторию камеры по датчикам + команды + сырые датчики. В каждом опыте на тех же весах и тех же сильных кадрах меняется один указанный вход. В последнем столбце отрицательное число означает, что вмешательство увеличило MSE относительно штатных входов.</p>'+
                 tab(["Вмешательство","MSE со штатными входами","MSE после вмешательства","Снижение MSE после вмешательства [95% ДИ]"],[[desc[r["condition"]],f(r,"mse_ref",3),f(r,"mse_new",3),ci(r)] for r in rr])+effect)
        switch_section(sheet,fp.parent,"prospective-1" if root.name=="confirmation" else root.name,label(a),name,tab,ci,num)
        images=root/"examples"
        for item in sorted(images.glob("*--input.png"))[:2]:
            pre=item.name.split("--")[0];tags=[("Размытая картинка","input"),("Резкий эталон","sharp"),*[(ARMS[t],a+"-"+t) for t in ARMS]]
            grid='<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:10px">'
            for lbl,tag in tags:
                uri=(images/(pre+"--"+tag+".png")).as_uri()
                grid+='<div><b style="font-size:12px">'+lbl+'</b><div style="width:185px;height:118px;overflow:hidden"><img style="width:384px;max-width:none;transform:translate(-100px,-48px)" src="'+uri+'"></div></div>'
            sheet("Один участок кадра для каждого набора входов",'<p>'+name+'. Маршрут и кадр '+pre+'. Одинаковый участок изображения от координат (100, 48), размер 185 × 118. Фрагменты сохранены с первого заранее выбранного seed.</p>'+grid+'</div>')
    for item in sorted(known,key=lambda t:{"prospective-4":-1,"prospective-3":0,"prospective-2":1,"confirmation":2,"maneuvers":3}[t[0].name]):add_cohort(*item)
    from confirmed_pairs import report_sections as completed_native_sections
    early_titles=[]
    for number in (2,3):
        at=len(sheets)
        if completed_native_sections(number,sheet,tab,label,ci,num):
            sheets[at]=sheets[at].replace("<h1>",'<h1 id="confirmed-series-'+str(number)+'">',1)
            early_titles.append(number)
    if (HERE/"mixed-switches/freeze.json").is_file():
        mixed=json.loads((HERE/"mixed-switches/freeze.json").read_text())
        switch_section(sheet,HERE,"prospective-2",label(mixed["arch"]),"Дополнительная независимая проверка на второй выборке.",tab,ci,num,True)
    terrain_section(sheet,tab,ci,num)
    crossed_section(sheet,tab,num)
    from signal_attribution import report as attribution_section
    attribution_section(sheet,tab,num,label)
    paired_training_section(sheet,tab,num)
    paired_component_section(sheet,tab,num)
    paired_plan_section(sheet,tab,ci,num)
    sensor_section(sheet,tab,ci,num)
    from location_report import section as location_section, choices as choice_section, choice_controller, exemplars, projected_examples, history_bottleneck, mixture_limits, learned_detail, grouped_detail, candidate_inputs
    location_section(sheet,tab,num,ci)
    choice_controller(sheet,tab,num)
    choice_section(sheet,tab,num,ci)
    exemplars(sheet,tab,num,ci)
    projected_examples(sheet,tab,num,ci)
    history_bottleneck(sheet,tab,num,ci)
    mixture_limits(sheet,tab,num,ci)
    learned_detail(sheet,tab,num,ci)
    grouped_detail(sheet,tab,num,ci)
    candidate_inputs(sheet,tab,num,ci)
    from supervision_report import supervision,independent as generator_independent,latent_views,photometric
    supervision(sheet,tab,num,ci)
    latent_views(sheet,tab,num,ci)
    photometric(sheet,tab,num,ci)
    from supervision_report import balanced_training_section, integrated_section, confidence_bound, fourth_rare_section
    from edge_profile_report import section as edge_profiles_section
    edge_profiles_section(sheet,tab,num,ci)
    from context_report import section as context_section, sources as context_sources, adaptation as frame_adaptation
    context_section(sheet,tab,num,ci)
    context_sources(sheet,tab,ci)
    frame_adaptation(sheet,tab,num,ci)
    from local_shutter_report import section as local_shutter_section, observation as local_observation, likelihood, calibration, selection as shutter_selection
    local_shutter_section(sheet,tab,num,ci)
    local_observation(sheet,tab,num,ci)
    likelihood(sheet,tab,num,ci)
    calibration(sheet,tab,num,ci)
    from telemetry_range_report import section as ranges_section
    ranges_section(sheet,tab,num,ci)
    shutter_selection(sheet,tab,num,ci,label)
    fourth_rare_section(sheet,tab,num,ci,label)
    confidence_bound(sheet,tab,num,ci)
    integrated_section(sheet,tab,num,ci)
    balanced_training_section(sheet,tab,num,ci)
    generator_independent(sheet,tab,num,ci,label)
    innovation_section(sheet,tab,num,label)
    geometry_section(sheet,tab,ci,num)
    sampling_section(sheet,tab,ci,num)
    ground_section(sheet,tab,ci,num)
    visibility_section(sheet,tab,ci,num)
    distance_section(sheet,tab,ci,num)
    budget_section(sheet,tab,ci,num)
    patch_section(sheet,tab,ci,num)
    ambiguity_section(sheet,tab,ci,num)
    convergence_section(sheet,tab,ci,num)
    confidence_section(sheet,tab,ci,num)
    legacy_section(sheet,tab,num)
    optical_section(sheet,"prospective-3",label,tab,ci,num)
    for series in (1,2):rare_section(sheet,series,label,tab,ci,num)
    start=base.index('<section>')
    if known:start=base.index('<section>',start+9)
    body=base[start:]
    if known:
        title="<section><h1>Какая надстройка лучше использует дополнительные входы?</h1>"
        pos=body.index(title);last=body.index("</section>",pos)+len("</section>")
        common=body[pos:last].replace("<h1>",'<h1 id="architecture-comparison">',1)
        body=body[:pos]+body[last:]
        sheets.insert(2,common)
        sheets[1]=sheets[1].replace("<h1>",'<h1 id="independent-metrics">',1)
        nav='<span style="font-size:12px"><a href="#independent-metrics">Качество на независимых кадрах</a> · <a href="#architecture-comparison">Все надстройки и пять наборов входов</a></span>'
        for heading,anchor,caption in [
                ('Какая команда помогла при смене движения возле контакта лапы?','command-sources','Какая команда помогла'),
                ('Сколько дали реальные сигналы при выборе резкой детали?','signed-pixel-quality','Попиксельные надстройки')]:
            tag='<h1>'+heading+'</h1>'
            for i,page in enumerate(sheets):
                if tag in page:
                    sheets[i]=page.replace(tag,'<h1 id="'+anchor+'">'+heading+'</h1>',1)
                    nav=nav.replace('</span>',' · <a href="#'+anchor+'">'+caption+'</a></span>')
                    break
        fresh=HERE/'conditioned-candidates/independent/gains.csv'
        if fresh.is_file():
            design=json.loads((fresh.parent/'freeze.json').read_text())
            expected='rgb' if design['rgb']==design['full'] else 'selected_rgb'
            outcome=next(r for r in rows(fresh) if r['group']=='strong' and r['before']==expected and r['after']=='full')
            for i,page in enumerate(sheets):
                tag='<h1>Переносится ли польза генератора деталей на независимые маршруты?</h1>'
                if tag in page:
                    sheets[i]=page.replace(tag,'<h1 id="confirmed-generator">Переносится ли польза генератора деталей на независимые маршруты?</h1>')
                    break
            nav=nav.replace('</span>',' · <a href="#confirmed-generator">Независимая проверка генератора деталей</a></span>')
            nav+='<div style="font-size:13px;margin:5px 0">Генератор деталей, новая проверка на '+outcome['frames']+' сильных кадрах. Снижение MSE полного входа сверх выбранной RGB-базы '+ci(outcome)+'.</div>'
        if early_titles:
            links=' · '.join('<a href="#confirmed-series-'+str(n)+'">Новый независимый тест, серия '+str(n)+'</a>' for n in early_titles)
            nav=nav.replace("</span>"," · "+links+"</span>")
            n=early_titles[-1]
            latest=HERE/f"round{n}"/f"prospective-{n}"/"completed-pairs.csv"
            locked=HERE/f"round{n}"/"freeze.json"
            if latest.is_file() and locked.is_file():
                chosen=json.loads(locked.read_text())["selected"]
                complete=rows(latest)
                for arch in dict.fromkeys((chosen["full"],chosen["balanced"])):
                    measured={r["comparison"]:r for r in complete if r["arch"]==arch}
                    best=measured.get("all_vs_best_rgb")
                    matched=measured.get("all_matched")
                    if best is None and matched is None:continue
                    parts=[]
                    if best:parts.append('относительно лучшей модели только по картинке '+ci(best))
                    if matched and (not best or best["base_arch"]!=arch):
                        parts.append('относительно той же надстройки только по картинке '+ci(matched))
                    role="основной финалист" if arch==chosen["full"] else "дополнительный финалист"
                    nav+='<div style="font-size:13px;margin:5px 0">Серия '+str(n)+', '+role+' «'+label(arch)+'», '+(best or matched)["frames"]+' сильных кадров. Снижение MSE при входе «картинка + траектория камеры + команды + датчики» '+', '.join(parts)+'.</div>'
                    break
        sheets[0]=sheets[0].replace("</h1>","</h1>"+nav,1)
    prefix=prefix.replace("</style>",".main-result p{font-size:14px;line-height:1.19;margin:5px 0}.main-result td,.main-result th{padding:3px 6px}.main-result h1{margin:0 0 4px}</style>")
    sections=''.join(sheets).replace("<section><h1>Сколько дали",'<section class="main-result"><h1>Сколько дали')
    sections=sections.replace("<section><h1>Помогает ли показать одну резкую сцену",'<section class="compact-figure"><h1>Помогает ли показать одну резкую сцену')
    sections=sections.replace("<section><h1>Какие входы меняют пиксели",'<section class="compact-figure"><h1>Какие входы меняют пиксели')
    sections=sections.replace("<section><h1>Помогают ли входы, когда",'<section class="compact-figure"><h1>Помогают ли входы, когда')
    sections=sections.replace("<section><h1>Умеет ли DeepBlind выбрать разное",'<section class="compact-figure"><h1>Умеет ли DeepBlind выбрать разное')
    sections=sections.replace("<section><h1>Помогают ли команды в кадрах, где",'<section class="compact-figure"><h1>Помогают ли команды в кадрах, где')
    sections=sections.replace("<section><h1>Как выглядит восстановление в кадре с минимальной глубиной",'<section class="compact-figure"><h1>Как выглядит восстановление в кадре с минимальной глубиной')
    for heading in ('Как выглядит результат выбранной попиксельной надстройки?','Какая ошибка возникает между пятью точками экспозиции?',
                    'Насколько важен локальный выбор знака фотометрической поправки?'):
        sections=sections.replace('<section><h1>'+heading,'<section class="compact-figure"><h1>'+heading)
    prefix=prefix.replace("</style>",".compact-figure p{margin:5px 0;line-height:1.26}.compact-figure td,.compact-figure th{padding:4px 6px}.compact-figure h1{margin-bottom:5px}</style>")
    prefix=prefix.replace('</style>','.catalog th,.catalog td{padding:2px 6px}.catalog-notes{break-inside:avoid}</style>')
    sections=sections.replace('<section><h1>В каких условиях помогает каждый вход?', '<section class="motion-groups"><h1>В каких условиях помогает каждый вход?')
    prefix=prefix.replace('</style>', '.motion-groups p{font-size:14px;line-height:1.2;margin:5px 0}.motion-groups h1{margin:0 0 5px}.motion-groups .groups th,.motion-groups .groups td{padding:3px 4px}</style>')
    result=prefix+sections+body
    # Label this development population where the reader sees its numbers.
    import re
    result=re.sub(r'<section>(<h1(?: [^>]*)?>Серия [23]\. Какие сравнения завершены)',r'<section class="completed-comparison">\1',result)
    for heading in ('Какая часть выигрыша проявилась при включении самого сигнала?',
                    'Помогает ли траектория точнее восстановить контуры предметов?'):
        result=result.replace('<section><h1>'+heading,'<section class="completed-comparison"><h1>'+heading)
    result=result.replace('</style>', '.completed-comparison p{font-size:14px;line-height:1.2;margin:6px 0}.completed-comparison td,.completed-comparison th{padding:4px 6px}.completed-comparison h1{margin-bottom:5px}</style>')
    def qualify(section):
        item=section.group(0)
        if any(tag in item for tag in ("1155","Валидация манёвров","валидационных семейств манёвров","Валидация с манёврами","валидации манёвров","двух непересекающихся троек валидационных")):
            item=item.replace("</h1>","</h1><p style='font-size:12px'>Валидация дополнительных манёвров охватывает шесть семейств на ровном рельефе. Основные независимые тесты включают три типа рельефа.</p>",1)
        return item
    result=re.sub(r"<section(?: [^>]*)?>.*?</section>",qualify,result,flags=re.S)
    (HERE/"report.html").write_text(result)
    with tempfile.TemporaryDirectory() as tmp:
        dest=HERE/"report.partial.pdf"
        subprocess.run(["google-chrome","--headless=new","--no-sandbox","--disable-gpu","--disable-dev-shm-usage","--no-pdf-header-footer",
            "--user-data-dir="+tmp,"--print-to-pdf="+str(dest),(HERE/"report.html").as_uri()],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,check=True)
        dest.replace(HERE/"report.pdf")
        exports=HERE.parents[3]/"exports"
        exports.mkdir(exist_ok=True)
        target=exports/"SharpStep-Go2-DeepBlind-сигналы-2026-12-06.pdf"
        temp=target.with_suffix(".partial.pdf")
        shutil.copyfile(HERE/"report.pdf",temp)
        temp.replace(target)
if __name__=="__main__":
    with (HERE/".pdf-publisher.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()
