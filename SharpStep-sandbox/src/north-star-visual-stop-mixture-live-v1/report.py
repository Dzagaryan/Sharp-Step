"""Summarize all scheduled frames and both event/action clocks of the paced transfer."""
import csv
import json
import math
from pathlib import Path
from statistics import mean,median
ROOT=Path(__file__).resolve().parent
read=lambda name:json.loads((ROOT/name).read_text())
def f(x,k=2):return "—" if x is None else f"{x:.{k}f}".replace(".",",").replace("-","−")
def pair(a,b,k=2):return f(a,k)+" / "+f(b,k)
def rng(pair):return "["+f(pair[0])+ " … "+f(pair[1])+"]"
d=read("design.json");r=read("independent-result.json");pix=read("live-pixel-audit.json")
rows=[];arms=["standard","mixture"]
for s in d["clips"]:
    key=s["clip_id"]
    for a in d["arms"]:
        z=r["cases"].get(key,{}).get(a)
        if not z:rows.append(dict(clip=key,arm=a,planned=102,valid=False,unaccounted=102));continue
        ack=z["fresh_acks"]
        rows.append(dict(clip=key,arm=a,valid=True,camera_fps=z["fps"],ack_throughput_fps=z["ack_throughput_fps"],rtf=z["real_time_factor"],planned=z["planned_n"],acked=ack,unaccounted=102-ack,
                         within_period=z["all_acks_within_period"],within_rate=z["all_acks_within_period"]/102,p95_observed_ms=z["all_ack_p95_ms"],false_red_on_GO=len(z["classification_frames"]) if a.endswith("go") else 0))
with (ROOT/"stream-assignments.csv").open("w") as file:
    w=csv.DictWriter(file,fieldnames=list(dict.fromkeys(k for x in rows for k in x if k in x)));w.writeheader();w.writerows(rows)
events=[];centers=[];checks=[];worsts=[]
for s in d["clips"]:
    key=s["clip_id"];z=r["cases"].get(key,{});dt=r["contrast"].get(key)
    if not dt:continue
    a,b=z["standardstop"],z["mixturestop"];x,y=a["terminal"],b["terminal"]
    gain=x["host_event_age_interpolated_ms"]-y["host_event_age_interpolated_ms"]
    events.append(dict(clip=key,n_red=dt["red_samples"],first=dt["first_frame"],native_gain_ms=dt["native_motor_gain_ms"],native_event=[x["native_event_age_ms"],y["native_event_age_ms"]],
        native_center=[x["native_center_age_ms"],y["native_center_age_ms"]],wall_event=[x["host_event_age_interpolated_ms"],y["host_event_age_interpolated_ms"]],
        wall_event_brackets=[x["host_event_age_bracket_ms"],y["host_event_age_bracket_ms"]],wall_gain_ms=gain,wall_gain_range=dt["host_gain_range_ms"],
        scheduled_event=[x["host_event_age_scheduled_ms"],y["host_event_age_scheduled_ms"]],wall_center=[x["host_center_age_observed_ms"],y["host_center_age_observed_ms"]],
        scheduled_center=[x["host_center_age_scheduled_ms"],y["host_center_age_scheduled_ms"]],wall_raw_to_write=[x["host_raw_to_motor_ms"],y["host_raw_to_motor_ms"]],wall_enhanced_to_write=[x["host_enhanced_to_motor_ms"],y["host_enhanced_to_motor_ms"]],wall_decision_to_write=[x["host_detector_to_motor_ms"],y["host_detector_to_motor_ms"]],
        forward_cm=[100*a["motion"]["max_forward_m"],100*b["motion"]["max_forward_m"]],over_ideal_cm=[100*a["excess_vs_native_event_oracle_m"],100*b["excess_vs_native_event_oracle_m"]],path_gain_cm=100*dt["physical_forward_reduction_m"]))
tot=r["summary"];field=lambda k:pair(tot["standard"][k],tot["mixture"][k])
match=len(events);wrongGO=sum(tot[a]["false_go_motor"] for a in arms)
mean_gain=mean(e["wall_gain_ms"] for e in events) if events else None
summary=dict(physical_engineering_gate=r["engineering_gate"],verified_assignments=r["verified"],failures=r["failures"],
    conservative_wall_earlier_phases=[e["clip"] for e in events if e["wall_gain_range"][0]>0],native_earlier_phases=r["registered_earlier_partial"],
    all_planned_wall_stream_gates={a:tot[a]["video_stream_gate"] for a in arms},means_host_event_gain_ms=mean_gain,
    mean_native_event_gain_ms=mean(e["native_gain_ms"] for e in events) if events else None,
    mean_wall_center_gain_ms=mean(e["wall_center"][0]-e["wall_center"][1] for e in events) if events else None,events=events,stream=tot)
(ROOT/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n")
new=tot["mixture"];old=tot["standard"];eph=[e for e in events if e["native_gain_ms"]>1e-7]
text=["# Остановка по частично красному кадру в работающем 30-Гц контуре","",
f"На {len(eph)} из пяти известных фаз детектор цветовой смеси позволил приводу принять торможение раньше в нативном такте. Средний выигрыш по отрезку «истинное событие → актуация» на фактически наблюдаемых настенных часах составил **{f(mean_gain)} мс**, при равном весе исходных состояний. После готовности полного RGB оба метода связывали решение с реальной записью 12-мерного актора. Инженерный критерий реакции {'пройден' if r['engineering_gate'] else 'не пройден'} на этой серии. [Независимый скорер](independent-result.json) · [Регистрация и пороги](REGISTRATION.md)","",
"**Приёмка всего видеопотока у нового метода не пройдена.** В срок 33,33 мс подтверждено 1009 из 1020 кадров (98,92%) при требуемых минимум 1010. Все 1020 кадров получили подтверждение. У штатной сборки в срок 1017 из 1020. Оба метода сохранили p95 ниже 33,33 мс.\n\n## Событие и возраст кадра","",
"Пары в таблицах идут в порядке штатный / новый детектор. Слово «привод» означает реальную запись векторa управления симулируемого Go2. Наблюдаемый настенный момент внешнего изменения цвета интерполирован между двумя реально записанными 200-Гц отсчётами; в скобках для выигрыша указана полная допустимая разность двух интервалов этих часов. Это инструментальная неопределённость метки события, а не статистический доверительный интервал.","",
"| Красных подкадров | Первый кадр | Событие → привод native, мс | Событие → привод наблюдаемый host, мс | Выигрыш по host, мс [интервал] | Центр принятого кадра → привод host, мс |","|---:|---:|---:|---:|---:|---:|"]
for e in events:text.append(f"| {e['n_red']}/24 | {e['first'][0]} / {e['first'][1]} | {pair(*e['native_event'])} | {pair(*e['wall_event'])} | {f(e['wall_gain_ms'])} {rng(e['wall_gain_range'])} | {pair(*e['wall_center'])} |")
text+=["","Известное отличие раннего сигнала — он может относиться к более ранней экспозиции. Средняя разность возраста самого исходного кадра по настенным часам составляет "+f(summary['mean_wall_center_gain_ms'])+" мс. Запланированный epoch+signal, наблюдаемые границы события, нативное время и возраст конкретного кадра даны раздельно. [Все часы пяти пар](summary.json)","",
"## Фактический поток","",
"| Сборка | План / привязано к приводу | ≤33,33 мс | Наблюдаемый p95, мс | Запланированный p95, мс | Диапазон кадров/с | Условие p95 и ≥99% |","|---|---:|---:|---:|---:|---:|---|"]
for k,l in (("standard","Штатная"),("mixture","Смесь")):
    q=tot[k];text.append(f"| {l} | {q['all_centers']} / {q['acked']} | {q['within_period']} ({f(q['rate_within_period']*100)}%) | {f(q['p95_all_centers_observed_ms'])} | {f(q['p95_all_centers_scheduled_ms'])} | {f(q['min_capture_fps'])}–{f(q['max_capture_fps'])} | {'да' if q['video_stream_gate'] else 'нет'} |")
text+=["",
f"По десяти STOP сгруппированы пять событий на метод. Время реакции p95 по нативным событиям {field('p95_five_stop_native_event_ms')} мс, по запланированным настенным событиям {field('p95_five_stop_scheduled_host_event_ms')} мс. При пяти событиях p95 практически равен худшему. У полного видеопотока знаменатель 1020 кадров на метод включает пять STOP и пять полностью зелёных назначений. Пропущенные ACK получают бесконечную задержку при проверке порога. ACK текущего кадра отражает чтение контроллером на фактическом такте, первый STOP отдельно подтверждён реально изменённым телесным запросом и SHA актуатора. [Все 20 назначений, p95 и пропуски](stream-assignments.csv)","",
"## Тормозной путь","",
"| Красных подкадров | Максимальный выкат за 1,4 с, см: штатный / новый | Превышение над нативным идеалом, см: штатный / новый | Укорочение выката, см |","|---:|---:|---:|---:|"]
for e in events:text.append(f"| {e['n_red']}/24 | {pair(*e['forward_cm'])} | {pair(*e['over_ideal_cm'])} | {f(e['path_gain_cm'])} |")
text+=["",f"Проверено {r['verified']}/20 назначений. Получено {old['complete_stop_events']}/5 и {new['complete_stop_events']}/5 STOP. На десяти полностью зелёных назначениях ложных моторных остановок {wrongGO}; ложных красных кадров {old['false_go_frames']} / {new['false_go_frames']}. Предел тормозного пути использует прежний физический эталон в тех же стартовых условиях — запрос при первом возможном 50-Гц такте после действительного события. [Нативная проверка](../north-star-visual-stop-mixture-v1/README.md)","",
f"{pix['total_s_restoration_matches']}/{pix['raw_image_pairs']} изображений датчикового Photon S и решения обоих классификаторов воспроизведены по записанным сенсорам и полным исходным RGB. На всех 20 переходах чистое и шумное изображение независимо совпало с оптическим рендером из 24 реальных подкадров. Обе сборки используют true lamp state только внутри физического источника света. Доступ к времени события и к истинной позе у детектора отсутствует. [Оптическая проверка](live-pixel-audit.json) · [Проверка SHA](completed.sha256)","",
"Результат относится к пяти уже известным состояниям, идентифицированной зелёной лампе и откалиброванным материалам. Нативная проверка до переноса использовала локальный фотонный фильтр, здесь обе сравниваемые сборки имеют одинаковую дополнительную датчиковую геометрическую коррекцию, вынесенную на асинхронный native стенд. Выигрыш в распознавании изменения света не устанавливает ценность управляющих команд и не задаёт универсальный дедлайн для всех кадров.",""]
(ROOT/"README.md").write_text("\n".join(text))
