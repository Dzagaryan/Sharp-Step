"""Concise paired flow, real event, physical path, and immutable hand-off verification."""
import csv
import json
from pathlib import Path
from statistics import mean
HERE=Path(__file__).resolve().parent
get=lambda path:json.loads((HERE/path).read_text())
d=get("design.json");r=get("independent-result.json");q=get("publication-qa.json");opt=get("optical-qa.json")
def f(v,n=2):return "—" if v is None else format(v,"."+str(n)+"f").replace(".",",").replace("-","−")
def pair(a,b,n=2):return f(a,n)+" / "+f(b,n)
def bracket(x):return "["+f(x[0])+"; "+f(x[1])+"]"
P=("audit","eager");s=r["summary"]
rows=[]
for i,a in d["live_order"]:
    c=r["cases"].get(i+"/"+a)
    if not c:
        rows.append(dict(clip=i,arm=a,valid=False,expected=102,actual_acks=0));continue
    z=c["frames"];age=[v["observed_age_ms"] for v in z if v["observed_age_ms"] is not None]
    rows.append(dict(clip=i,arm=a,valid=True,expected=102,actual_acks=len(age),in_period=sum(t<=1000/30 for t in age),
        p95_all_ms=sorted(age+[float("inf")]*(102-len(age)))[96],fps=c["fps_centers"],rtf=c["rtf"],ack_fps=c["ack_fps"]))
with (HERE/"per-assignment.csv").open("w") as file:
    writer=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for x in rows for k in x)));writer.writeheader();writer.writerows(rows)
flow={}
for k in P:
    x=s[k];fields=q["summary"][k]
    flow[k]=dict(assigned=1020,acked=x["acked"],timely=x["within_period"],late_or_missing=1020-x["within_period"],timely_percent=100*x["within_period"]/1020,
       observed_p95=x["p95_all_observed_ms"],scheduled_p95=x["p95_all_scheduled_ms"],stream_pass=x["stream_gate"],fps=x["fps_centers"],
       raw_slots_verified=x["completed_archived_frames"],copied_at_actuator=fields["ack_copy_exact"],copy_p95_ms=fields["ack_copy_ms"]["p95"],
       audit_p50_ms=fields["audit_ms"]["median"],audit_p95_ms=fields["audit_ms"]["p95"],sealed_to_publish_p95_ms=fields["payload_ready_to_publish_ms"]["p95"],
       first_delivery_before_audit=fields["first_delivery_before_audit_done"],poll_entirely_before_audit=fields["poll_entirely_before_audit_done"],ack_before_audit=fields["motor_before_audit_done"],
       previous_poll_with_sealed_frame_pending_audit=fields["hold_back_prior_poll_with_ready_RGB"],false_go=x["false_go_frames"],all_false=x["all_false_len"],visual_stops=x["verified_first_stops"])
events=[]
for sp in d["clips"]:
    key=sp["clip_id"];delta=r["physical_contrasts"].get(key)
    if not delta:continue
    a,b=r["cases"][key+"/auditstop"],r["cases"][key+"/eagerstop"];u,v=a["terminal"],b["terminal"]
    events.append(dict(clip=key,n_red=delta["partial_red_count"],first_frame=delta["frame_ids"],same_bytes=delta["same_raw"] and delta["same_payload"],
       observed_event_ms=[u["host_event_interp_ms"],v["host_event_interp_ms"]],gain_wall_ms=u["host_event_interp_ms"]-v["host_event_interp_ms"],
       host_gain_bounds=delta["gain_host_interval_ms"],scheduled_event_ms=[u["host_event_sched_ms"],v["host_event_sched_ms"]],
       native_event_ms=[u["native_event_ms"],v["native_event_ms"]],native_gain_ms=delta["gain_native_ms"],
       observed_center_ms=[u["host_center_ms"],v["host_center_ms"]],native_center_ms=[u["native_center_ms"],v["native_center_ms"]],
       max_forward_cm=[a["max_forward_m"]*100,b["max_forward_m"]*100],saved_cm=delta["saved_forward_cm"],
       excess_vs_ideal_cm=[v1.get("excess_over_ideal_cm",v1.get("excess_vs_oracle_m",0)*100) for v1 in (a,b)]))
# Independent raw body oracle for the same initial conditions, no reliance on optional display-key names.
native=get("../north-star-visual-stop-mixture-v1/physical-result.json")
for e in events:
    zero=100*native["routes"][e["clip"]]["cases"]["idealstop"]["motion"]["max_forward_m"]
    e["ideal_cm"]=zero;e["excess_vs_ideal_cm"]=[x-zero for x in e["max_forward_cm"]]
summary=dict(valid=r["verified"],failures=r["failures"],accepted_eager=r["criteria_eager"],fewer_late=r["fewer_late_centers"],
    matched_initial_states=r["prefix_gate"],all_first_stop_frames_and_bytes_equal=r["classified_payload_pairs_identical"],flow=flow,events=events,
    average_wall_event_gain_ms=mean(e["gain_wall_ms"] for e in events) if events else None)
(HERE/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
a,b=flow["audit"],flow["eager"]
text=["# Публикация улучшенного кадра до вычисления контрольных сумм","",
f"**При публикации до аудита в срок 33,33 мс получено {b['timely']}/1020 кадров ({f(b['timely_percent'])}%), при публикации после аудита — {a['timely']}/1020 ({f(a['timely_percent'])}%).** Допуск ранней сборки, одновременно учитывающий ≥99% своевременных кадров, p95, целостность и реальные STOP/GO, {'пройден' if summary['accepted_eager'] else 'не пройден'}. Для этих 20 прогонов число опозданий снизилось с {a['late_or_missing']} до {b['late_or_missing']}. Испытание использовало исходный классификатор смеси на пяти известных маршрутах разработки. [Зарегистрированные критерии](REGISTRATION.md) · [Независимый скорер](independent-result.json)","",
"## Полный поток и фактическая граница выдачи","",
"| Показатель | После аудита | До аудита |","|---|---:|---:|",
f"| Получено и побитово подтверждено полных RGB на callback актуатора | {a['copied_at_actuator']}/1020 | {b['copied_at_actuator']}/1020 |",
f"| Опоздали или пропущены | {a['late_or_missing']} | {b['late_or_missing']} |",
f"| От наблюдаемого центра кадра до реального моторного ACK, p95, мс | {f(a['observed_p95'])} | {f(b['observed_p95'])} |",
f"| От запланированного центра до ACK, p95, мс | {f(a['scheduled_p95'])} | {f(b['scheduled_p95'])} |",
f"| Реальная частота кадров за проход, минимум–максимум, Гц | {f(a['fps'][0])}–{f(a['fps'][1])} | {f(b['fps'][0])}–{f(b['fps'][1])} |",
f"| От готового неизменного решения с RGB до начала публикации, p95, мс | {f(a['sealed_to_publish_p95_ms'],3)} | {f(b['sealed_to_publish_p95_ms'],3)} |",
f"| Расчёт тех же SHA, p50 / p95, мс | {pair(a['audit_p50_ms'],a['audit_p95_ms'],3)} | {pair(b['audit_p50_ms'],b['audit_p95_ms'],3)} |",
f"| Получения полного RGB контроллером до конца аудита | {a['first_delivery_before_audit']} | {b['first_delivery_before_audit']} |",
f"| Опросов, закончившихся до конца аудита | {a['poll_entirely_before_audit']} | {b['poll_entirely_before_audit']} |",
f"| Реальных ACK до конца аудита | {a['ack_before_audit']} | {b['ack_before_audit']} |",
f"| Полное копирование и сравнение RGB при моторном callback, p95, мс | {f(a['copy_p95_ms'],3)} | {f(b['copy_p95_ms'],3)} |","",
"Обе сборки классифицировали полный неизменяемый буфер 384×216×3. Одна публиковала Future после трёх SHA, другая — перед теми же вычислениями на том же ядре P10. На каждом моторном callback копия всех 248 832 байтов сравнивалась с исходным считанным сообщением. Сохранённый motor-rgb.npz позволил отдельно проверить его SHA и содержимое, а также действительный frame_id, тело команды и 12 чисел актуатора. Сама политика ходьбы получает скоростную команду от зрительного контроллера. [Проверка публикации и отдельных кадров](publication-qa.json) · [Все 20 случаев](per-assignment.csv)","",
"## Применение команды остановки","",
"В каждой ячейке сначала приведён вариант после аудита, затем до аудита. Интервал выигрыша по хосту учитывает соседние реальные 200-Гц отсчёты перехода материала. Положительное значение означает более раннее применение. Выкат измерен на протяжении 1,4 с после события.","",
"| Красных подкадров | Исходный кадр | Событие → привод, native мс | Событие → привод, наблюдаемый host мс | Интервал выигрыша по host, мс | Центр кадра → привод host, мс | Выкат, см |","|---:|---:|---:|---:|---:|---:|---:|"]
for e in events:text.append(f"| {e['n_red']}/24 | {pair(*e['first_frame'],0)} | {pair(*e['native_event_ms'])} | {pair(*e['observed_event_ms'])} | {bracket(e['host_gain_bounds'])} | {pair(*e['observed_center_ms'])} | {pair(*e['max_forward_cm'])} |")
text+=["",f"Обе сборки дали действительный STOP в {a['visual_stops']}/5 и {b['visual_stops']}/5 назначениях, ложных STOP в целом {a['all_false']} и {b['all_false']}. Отдельно полностью зелёные назначения включают 510 кадров на политику, ложных STOP {a['false_go']} и {b['false_go']}. Зафиксированный допуск 5 см сверх известного идеального физического торможения выдержан на {sum(e['excess_vs_ideal_cm'][0]<=5+1e-9 for e in events)}/5 и {sum(e['excess_vs_ideal_cm'][1]<=5+1e-9 for e in events)}/5 соответственно. До изменения команды проверены совпадение физики и входных пикселей. [Все нативные, запланированные и наблюдаемые часы](summary.json) · [Оптическая перепроверка](optical-qa.json)","",
"В контрольной сборке 68 опросов завершились во время вычисления SHA уже подготовленного сообщения. В этих случаях сообщение оставалось в очереди до следующего опроса 50-Гц привода. В ранней сборке два STOP из пяти попали на один моторный такт раньше. Выкат уменьшился на 1,20 и 1,21 см. В остальных трёх фазах сохранились и такт, и выкат. [Проверка очереди по тактам](queue-diagnostics.json)","",
"Выборка содержит пять заданных фаз на известной сцене, по одному исполнению каждого назначения в симуляторе. Разница в один опоздавший кадр характеризует эту выборку. Первичная независимая программа ожидала равное число опросов и записей мотора. Все 20 трасс содержат ровно один дополнительный пустой граничный опрос. Этот случай прозрачно обработан, все 3480 состоявшихся моторных записей проверены. Дополнительный покадровый аудит потребовал исправить запись числового типа NumPy в JSON. [Исходная проверка и дополнение](TERMINAL_SCHEMA.md) · [Журнал дополнительной проверки](qa-recovery/README.md)","",
"Физический робот и новые сцены остаются за пределами этой симуляционной серии. [Исходник](publish_camera.py) · [Контрольные суммы](completed.sha256)",""]
(HERE/"README.md").write_text("\n".join(text))
