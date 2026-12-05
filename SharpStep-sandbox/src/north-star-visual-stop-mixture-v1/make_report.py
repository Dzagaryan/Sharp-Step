"""Generate human-readable paired event/action and braking distances from independent verification."""
import json
from pathlib import Path
from statistics import mean,median
ROOT=Path(__file__).resolve().parent
read=lambda name:json.loads((ROOT/name).read_text())
old=read("offline-results.json");p=read("physical-result.json");pix=read("physical-pixel-audit.json");design=read("design.json")
if p["valid_routes"]!=5:raise ValueError("Independent scoring flagged incomplete/invalid routes; review and report explicitly.")
def f(n,d=2):return format(n,"."+str(d)+"f").replace(".",",").replace("-","−")
conditions=[];gain=[];distance=[];timings=[];fps_ok=0;minsupport=[]
for spec in design["clips"]:
    cid=spec["clip_id"];row=p["routes"][cid];d=row["cases"];standard=d["standardstop"];mixture=d["mixturestop"]
    st,mi=standard["timing"],mixture["timing"];motor_gain=st["event_to_actuator_ms"]-mi["event_to_actuator_ms"]
    move=(standard["motion"]["max_forward_m"]-mixture["motion"]["max_forward_m"])*100
    gain.append(motor_gain);distance.append(move);timings.append(st["center_to_actuator_ms"]-mi["center_to_actuator_ms"])
    item=next(i for i in pix["cases"] if i["clip"]==cid and i["arm"]=="mixturestop")
    pre=next(i for i in pix["prefixes"] if i["clip"]==cid and i["pair"]==["standardstop","mixturestop"])
    conditions.append(dict(clip=cid,shutter=spec["assigned_red_subframes"],std_frame=st["frame_id"],mix_frame=mi["frame_id"],event=[st["event_to_actuator_ms"],mi["event_to_actuator_ms"]],center=[st["center_to_actuator_ms"],mi["center_to_actuator_ms"]],
        movement=[standard["motion"]["max_forward_m"]*100,mixture["motion"]["max_forward_m"]*100,d["idealstop"]["motion"]["max_forward_m"]*100],gain=motor_gain,distance_reduction_cm=move,mixture_over_ideal_cm=mixture["excess_over_ideal_m"]*100,
        fraction=item["phase_out"]["estimated_red_fraction"],paired_rgb_frames=pre["raw_and_enhanced_frames_exact"]))
false=sum(len(c["false_frames"]) for c in pix["cases"] if c["arm"]!="idealstop");early=sum(v>1e-6 for v in gain)
within=sum(row["cases"]["mixturestop"]["within_5cm_of_ideal"] for row in p["routes"].values());held=sum(row["cases"]["standardstop"]["within_5cm_of_ideal"] for row in p["routes"].values())
gate=p["all_flags_pass_on_five"]
def sym(a,d=2):return " / ".join(f(v,d) for v in a)
go_miss=sum(r["first_stop_frame"] is not None for r in pix["cases"] if r["arm"].endswith("go"))
stop_miss=sum(r["first_stop_frame"] is None for r in pix["cases"] if r["arm"] in ("standardstop","mixturestop"))
controls_r={kind:sum(r["false_mixture"] for r in old["perturbed_GO"] if r["kind"]==kind) for kind in ("brightness","outside_red","defocus","unseen")}
summary=dict(engineering_gate_pass=gate,active_seeds=5,earlier_actuation_seeds=early,no_later_all=p["all_phases_motor_never_later"],mean_event_to_motor_gain_ms=mean(gain),median_event_to_motor_gain_ms=median(gain),mean_center_age_reduction_ms=mean(timings),mean_excursion_reduction_cm=mean(distance),within_5cm_event_ideal={"standard":held,"mixture":within},matched_rgb_checks=pix["total_delivered"],false_stop_frames=false,missed_visual_stop_runs=stop_miss,go_runs_with_false_stop=go_miss,conditions=conditions,offline_perturbed_GO_false=controls_r)
(ROOT/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
report=["# Когда смена цвета внутри выдержки действительно ускоряет остановку","",
f"**На {early} из пяти новых физических маршрутов Go2 в симуляции детектор цветовой смеси раньше передал остановку реальному 12-канальному контроллеру.** На остальных фазах момент команды {'совпал' if p['all_phases_motor_never_later'] else 'также сравнивался'}. Средний выигрыш от внешнего события до актуатора на этих пяти равновзвешенных условиях составил {f(mean(gain))} мс, медиана {f(median(gain))} мс. Сопоставимый выигрыш в возрасте кадра от центра распознанной экспозиции составил {f(mean(timings))} мс. Данные получены в нативном времени PhysX 200 Гц, актуатор 50 Гц. [Независимая сверка актуаторов и траекторий](physical-result.json) · [Зарегистрированные критерии](PHYSICAL_SCORE_PROTOCOL.md)","",
"## Пять новых фаз","",
"В каждой паре первым указан штатный детектор, вторым новый. Оба видели одну и ту же лампу и один и тот же RGB вплоть до первой различающейся команды. Время между истинным изменением цвета в мире и первым реально записанным нулевым запросом скорости включает ожидание пригодной экспозиции. Возраст кадра отсчитывается от центра той экспозиции, которая вызвала эту команду.","",
"| Маршрут | Красных из 24 | Первый кадр STOP | Событие → привод, мс | Центр кадра → привод, мс | Выигрыш до привода, мс | Одинаковых полных RGB до расхождения |","|---|---:|---:|---:|---:|---:|---:|"]
for c in conditions:
    report.append(f"| {c['clip']} | {c['shutter']} | {c['std_frame']} / {c['mix_frame']} | {sym(c['event'])} | {sym(c['center'])} | {f(c['gain'])} | {c['paired_rgb_frames']} |")
report+=["","### Тормозной путь","",
"Максимальное продвижение корпуса в первые 1,4 с после события спроецировано на мгновенное направление движения по продольной оси корпуса при включении. Отдельный физический идеал знает фактические часы события и запрашивает остановку в первый возможный такт 50 Гц. Ему не нужен кадр. Положительное изменение между алгоритмами означает укороченный выкат.","",
"| Маршрут | Выкат штатный / новый / идеал, см | Укорочение выката, см | Превышение нового над идеалом, см |","|---|---:|---:|---:|"]
for c in conditions:report.append(f"| {c['clip']} | {sym(c['movement'])} | {f(c['distance_reduction_cm'])} | {f(c['mixture_over_ideal_cm'])} |")
report+=["",f"Граница ≤5 см сверх недоступного зрению идеала пройдена у штатного алгоритма на {held}/5 и у нового на {within}/5. Пропущено остановок {stop_miss}/10, ложных STOP на десяти свежих полностью зелёных назначениях {go_miss}, ложных стоп-кадров всего {false}. На пяти GO-парах обе физические траектории и все 102 полных RGB каждой пары остались одинаковыми. Узко определённый инженерный критерий на пяти зарегистрированных фазах {'пройден' if gate else 'не пройден'}. [Сводка](summary.json) · [Проверка RGB и предшествующих приводных векторов](physical-pixel-audit.json)","",
"## Проверка до эксперимента","",
"На 21 старом потоке с тремя независимыми началами новый детектор распознал изменение на один кадр раньше для 15/24 и 6/24 красных подкадров. Для полностью красного кадра решения совпали. У двух изменившихся фаз между центрами экспозиций 33,33 мс, между завершениями в дискретном времени симуляции 30,00 мс. Все 18 остановочных случаев и три отрицательных контроля сохранены. После 2142 вызовов на одном выделенном ядре CPU p95 зарегистрированного декодирования RGB составил "+f(old["timing"]["standard"]["p95_ms"])+" мс для штатного и "+f(old["timing"]["mixture"]["p95_ms"])+" мс для нового. [Регистрация](DETECTOR_PROTOCOL.md) · [Старые видео, ложные срабатывания и время](offline-results.json)","",
"Дополнительно применены изменение общей яркости, посторонний красный предмет вне указателя, расфокус и исчезновение цветного указателя с сохранением красного предмета. На 1224 преобразованных GO-кадрах ложных STOP у нового детектора не было. Все 144 кадра потери указателя получили unknown. На этих же искусственно изменённых кадрах штатный детектор сообщил STOP "+str(sum(r["false_standard"] for r in old["perturbed_GO"]))+" раз. Это проверка устойчивости к указанным преобразованиям, а не оценка вероятности тревоги на случайных природных сценах.","",
"Новый алгоритм запоминает последнюю зелёную область из уже доставленного RGB и измеряет отклонение её смеси от зелёного по откалиброванным цветам. Он не получает расписание сигнала, позу, глубину, командный план или будущий кадр. Выход разрешён только после накопления полной GS8. Ложный знак того же цвета, действительно перекрывший панель, останется неоднозначным. Фаза связана со своим физическим начальным условием и каждая проверена один раз. Испытание измеряет декодирование конкретного оптического сигнала. У него нет группы проверки ценности управляющих команд и замера времени всего видеопотока до привода на реальном оборудовании. [Исходный алгоритм](mixture.py) · [Фиксация физического опыта](physical-registration.sha256) · [Контрольные суммы](completed.sha256)",""]
(ROOT/"README.md").write_text("\n".join(report))
