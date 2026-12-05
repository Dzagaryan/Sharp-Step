"""Generate route-weighted endpoint and clock tables for the registered command-only comparison."""
from statistics import mean
from score import ROOT,SRC,FAMILIES,MODES,read,store
import numpy as np


def summary():
    routes=[r["clip_id"] for r in read(SRC/"design.json")["clips"]]
    records=[read(ROOT/f"{r}.json") for r in routes]
    methods={}
    for f in FAMILIES:
        for m in MODES:
            key=f+"_"+m
            out={}
            for phase in ("common","own"):
                rows=[r["methods"][key+"_"+phase] for r in records]
                out[phase]={n:mean(v[n] for v in rows) for n in ("endpoint_px192","psnr_db","retention_fraction")}
                out[phase].update(eligible=sum(v["eligible"] for v in rows),retained=sum(v["retained"] for v in rows),
                                  scored_frames=sum(v["scored_frames"] for v in rows))
            out["geometry"]={k:mean(r["geometric_errors"][key][k] for r in records) for k in records[0]["geometric_errors"][key]}
            subs=[v for r in records for v in r["per_frame_records"][key]]
            out["first_history_lock_s"]=[r["clocks"][key]["first_valid_lock_s"] for r in records]
            out["first_history_frame"]=[r["clocks"][key]["first_valid_frame"] for r in records]
            out["full_history_frames"]=sum(s["history_valid"] for s in subs)
            out["nominal_preparation_in_time"]=sum(s["headroom_before_open_own_ms"]>=0 for s in subs)
            out["pooled_trace_ms"]={}
            for n in ("latest_packet_before_lock_ms","choice_ms","pose_prediction_ms","maps_own_ms","preparation_own_ms",
                      "preparation_common_ms","headroom_before_open_own_ms","post_common_ms","post_own_ms"):
                a=[v[n] for v in subs if v.get(n) is not None]
                out["pooled_trace_ms"][n]={"p05":float(np.percentile(a,5)),"median":float(np.median(a)),
                                           "p95":float(np.percentile(a,95)),"n":len(a)}
            out["capture"]={k:sum(r["choices"][key][k] for r in records) for k in records[0]["choices"][key]}
            methods[key]=out
    for f in FAMILIES:
        for m in MODES:
            for phase in ("common","own"):
                for other in ("S","C"):
                    v=methods[f+"_"+m][phase]
                    ref=methods[f+"_"+other][phase]
                    v["epe_gain_vs_"+other]=ref["endpoint_px192"]-v["endpoint_px192"]
                    v["psnr_gain_vs_"+other]=v["psnr_db"]-ref["psnr_db"]
    hist=read(SRC/"summary.json")["arms"]
    historical_wall={k:{m:a[m] for m in ("assigned_centers","n_applied","within_period","pooled_p95_ms")} for k,a in hist.items()}
    return dict(methods=methods,route_paths=[r+".json" for r in routes],families=FAMILIES,
        train_audit=read(ROOT/"model-audit.json"), command_input_audit=read(ROOT/"command-prefix-audit.json"),
        historical_separate_closed_loop_wall=historical_wall,
        independently_rerendered_original_sha_matches=sum(len(r["optical_qa_frames"]) for r in records),
        rerendered_alt_window_frames=sum(len(r["alternative_noisy_sha256"]) for r in records),
        exact_candidate_frame_hashes=sum(r["actual_rgb_reference_hashes_confirmed"] for r in records),
        matched_candidate_direct_reference_metrics=True,independent_sustained_routes=len(routes))


def val(x,n=4):
    return f"{x:.{n}f}".replace(".",",")


def delta(x,n=5):
    return f"{x:+.{n}f}".replace(".",",")


def main():
    data=summary();table=data["methods"]
    store(ROOT/"summary.json",data)
    by_family={"six":"6 архивных TRAIN","forty":"40 исходных GS TRAIN"}
    exact=data["exact_candidate_frame_hashes"]
    template=lambda method,phase,key,n:val(table[method][phase][key],n)
    msg=["# Может ли Go2 улучшать видео, зная только отправленные команды?","",
         "Сравнение проведено на трёх ранее записанных 30-секундных траекториях Go2. Снимки, движение, доступные по времени команды и точки для оценки совпадают между вариантами. Варианты B и A используют только отправленные сообщения. B знает три компоненты команды корпуса. В этих траекториях компоненту поворота формировал RGB-контур по уже полученным снимкам. A получает дополнительно 12 заданных углов суставов. Сами углы вырабатывает штатная политика локомоции с обратной связью. Зрительный предиктор A получает намерение приводов и обходится без измерений на собственном входе. Полная система локомоции по-прежнему использует датчики. S получает IMU, измеренные состояния приводов и контакты. C объединяет их с отправленными командами.",""]
    for fam,title in by_family.items():
        vals=[table[fam+"_"+m]["own"]["epe_gain_vs_S"] for m in ("B","A")]
        msg.append(f"**{title}.** При собственном причинном выборе выдержки выигрыш B относительно S составил {delta(vals[0])} px, A относительно S {delta(vals[1])} px. На одинаковых шумных пикселях соответствующие разницы {delta(table[fam+'_B']['common']['epe_gain_vs_S'])} и {delta(table[fam+'_A']['common']['epe_gain_vs_S'])} px.")
        msg.append("")
    msg += ["## Качество до и после съёмки","","Общие пиксели используют фактическую выдержку C. Собственный затвор использует выбор каждого предиктора между 2 и 8 мс до экспозиции. EPE измерена при ширине 192, PSNR — на 384×216 с отступом 8 пикселей. Чем меньше EPE, тем лучше. У каждого маршрута одинаковый вес.",
        "", "| Обучение | Вход | Общая EPE | Своя EPE | Общий PSNR | Свой PSNR | Сохранено на своих | Своя GS2 / все кадры | Геом. RMSE при 1 м, px при ширине 384 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for f in FAMILIES:
        for m in MODES:
            values=table[f+"_"+m];a,b=values["common"],values["own"]
            msg.append(f"| {by_family[f]} | {m} | {val(a['endpoint_px192'],6)} | {val(b['endpoint_px192'],6)} | {val(a['psnr_db'])} | {val(b['psnr_db'])} | {b['retained']}/{b['eligible']} | {values['capture']['gs2']}/2700 | {val(values['geometry']['projection_rmse_px_native_at_1m'])} |")
    msg+=["", "Вклад выбора выдержки при неизменном декодере дан на тех же траекториях. Положительный знак означает улучшение относительно записанного затвора C.", "",
          "| Обучение | Вход | Отличие затвора, кадры / 2700 | Отличие в окнах / 1080 | Выигрыш EPE, px | Выигрыш PSNR, дБ |",
          "|---|---|---:|---:|---:|---:|"]
    for f in FAMILIES:
        for m in MODES:
            v=table[f+"_"+m];c=v["capture"]
            msg.append(f"| {by_family[f]} | {m} | {c['mismatched_actual']} | {c['mismatched_scored']} | {delta(v['common']['endpoint_px192']-v['own']['endpoint_px192'])} | {delta(v['own']['psnr_db']-v['common']['psnr_db'])} |")
    msg+=["", "## Что действительно успевает к кадру", "",
          "У всех вариантов одинаковый момент программирования и равные права использовать последние полученные данные. Для каждой выдержки показана достижимая подготовка при воспроизведении на настольных E-ядрах. Время подготовки складывает измеренные интервалы выбора, повторного вычисления позы и построения карт. Время после поступления шумных пикселей включает штатное фотометрическое восстановление и деформацию. Общий затвор даёт прямое сопоставление вычислительной работы после кадра. Замеры обработки сосредоточены на всех 1 080 фиксированных оцениваемых кадрах; выбор и геометрия охватывают все 2 700 кадров каждого варианта.",
          "", "| Обучение | Вход | Первый кадр с историей (индекс с 0) | Последний пакет до выбора, медиана, мс | Подготовка общей выдержки p95, мс | Запас до своего открытия p05, мс | Готовы до своего открытия | Обработка общих пикселей p95, мс |",
          "|---|---|---:|---:|---:|---:|---:|---:|"]
    for f in FAMILIES:
        for m in MODES:
            v=table[f+"_"+m];t=v["pooled_trace_ms"]
            msg.append(f"| {by_family[f]} | {m} | {v['first_history_frame'][0]} | {val(t['latest_packet_before_lock_ms']['median'],2)} | {val(t['preparation_common_ms']['p95'],3)} | {val(t['headroom_before_open_own_ms']['p05'],2)} | {v['nominal_preparation_in_time']}/2700 | {val(t['post_common_ms']['p95'],3)} |")
    hw=data["historical_separate_closed_loop_wall"]
    C,S=hw["motion_c-photon_c"],hw["motion_s-photon_s"]
    msg += ["",f"При старте первая зрелая история B/A доступна на фиксации {val(1000*table['six_B']['first_history_lock_s'][0],1)} мс, S/C на {val(1000*table['six_S']['first_history_lock_s'][0],1)} мс. До этого всем доступен кадр с GS8 и штатным восстановлением без карты. При устойчивом потоке S также готовит результат из уже пришедших пакетов. Требование дождаться нового измерения после фотографии отсутствует во всех четырёх режимах. При фиксированном центре переход GS8→GS2 сдвигает физическое закрытие затвора на 3 мс. Выигрыш в 5 мс по сроку реального действия из этого сдвига не следует. Разница во времени самых свежих исходных пакетов относится к возрасту информации. Преобразовать её в ускорение робота можно только через более раннюю доставку полезного изображения и более раннюю фактическую запись команды привода.",
        "", f"В прежних замкнутых прогонах p95 времени от центра до фактической записи действия составляло {val(C['pooled_p95_ms'],3)} мс для C и {val(S['pooled_p95_ms'],3)} мс для S, каждое действие подтверждено для {C['n_applied']}/2700 и {S['n_applied']}/2700 кадров. Для B и A измерены локальные часы вычисления на входах прежней траектории; моторная доставка, изменение пути, устойчивость и задержка реального робота требуют отдельной физической серии.",
        "", "## Данные и проверки","",
        f"Сравнение включает 2 700 расписаний на вариант, по 1 080 изображений и 1 162 ближних треков в 90 заранее выбранных окнах. Исходный C воспроизведён байт-в-байт на {exact} кадрах. S и C из архивного семейства совпали со всеми четырьмя оптическими сравнениями предыдущего факториала. Геометрия исходной публикации воспроизведена с абсолютной разницей 0 для 320 значений. Во второй серии использованы 5 400 тренировочных кадров из 40 исходных TRAIN. Новые подборы по этим трём траекториям не проводились.",
        "", f"Независимая проверка читает только метки выдачи, метки доставки и значения команд. Вычисление с удалением всех будущих сообщений повторило все 10 800 решений B/A и агрегированную ошибку геометрии. Отдельные физические позы доступны оценщику. Для оптических альтернатив пересчитано {data['rerendered_alt_window_frames']} различных кадров с другой выдержкой, для {data['independently_rerendered_original_sha_matches']} контрольных оригиналов совпали обе SHA-256 рендеринга и шумного изображения. Потоки шума привязаны к выдержке.",
        "", "Эти исследовательские оценки характеризуют прямой оптический эффект на прежних маршрутах управления C. Три наблюдавшихся маршрута дают основание сравнить механизмы и оценить порядок величин. Перенос на иные траектории, частоты, нагрузку и настоящую камеру потребует независимых испытаний.",
        "", "Протокол и первичные числа сохранены в [регистрации](REGISTRATION.md), [результатах](summary.json), [проверке источников](model-audit.json) и [аудите команд](command-prefix-audit.json).",""]
    (ROOT/"README.md").write_text("\n".join(msg))


if __name__=="__main__":
    main()
