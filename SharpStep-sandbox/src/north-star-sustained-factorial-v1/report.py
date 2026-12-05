"""Route-weighted optical contrasts from the factorial replay."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
OLD = ROOT.parent / "north-star-sustained-live-v1"
ARMS = ("CC", "CS", "SC", "SS", "raw_C", "raw_S")
METRICS = ("endpoint_px192", "psnr_db", "retention_fraction")


def read(path):
    return json.loads(path.read_text())


def compare(a,b):
    """Gain when going from b to a (lower EPE, higher PSNR and retention)."""
    return {k:(b[k]-a[k] if k=="endpoint_px192" else a[k]-b[k]) for k in METRICS}


def effects(arms):
    comparisons = {"pre_given_post_C":("CC","SC"), "pre_given_post_S":("CS","SS"),
                   "post_given_pre_C":("CC","CS"), "post_given_pre_S":("SC","SS"),
                   "joint":("CC","SS"), "pre_raw":("raw_C","raw_S")}
    out = {k:compare(arms[a],arms[b]) for k,(a,b) in comparisons.items()}
    out["interaction_post_gain_at_C_capture_minus_at_S_capture"] = {
        k:out["post_given_pre_C"][k]-out["post_given_pre_S"][k] for k in METRICS}
    out["pre_mean_of_two_decoders"] = {k:(out["pre_given_post_C"][k]+out["pre_given_post_S"][k])/2 for k in METRICS}
    out["post_mean_of_two_captures"] = {k:(out["post_given_pre_C"][k]+out["post_given_pre_S"][k])/2 for k in METRICS}
    assert all(abs(out["joint"][k]-out["pre_mean_of_two_decoders"][k]-out["post_mean_of_two_captures"][k])<1e-9 for k in METRICS)
    return out


def f(v):
    return f"{v:+.6f}".replace(".",",")


def main():
    clips = [r["clip_id"] for r in read(OLD/"design.json")["clips"]]
    items = {clip:read(ROOT/f"{clip}.json") for clip in clips}
    reference = read(OLD/"summary.json")["paired_primary_vs"]["motion_s-photon_s"]
    direct = read(OLD/"common-pixel-summary.json")
    means = {arm:{k:mean(r["scores"]["methods"][arm][k] for r in items.values()) for k in METRICS} for arm in ARMS}
    ef = effects(means)
    counts = {k:sum(r["c_ms_then_s_ms_frequency"][k] for r in items.values()) for k in ("22","28","82","88")}
    sampled = {k:sum(r["scoring_frame_frequency"][k] for r in items.values()) for k in counts}
    pooled = {}
    for arm in ARMS:
        m = [r["scores"]["methods"][arm] for r in items.values()]
        n = sum(v["eligible"] for v in m)
        pooled[arm] = dict(near_tracks=n, retained=sum(v["retained"] for v in m),
                           epe_px=sum(v["sum_endpoint_error"] for v in m)/n,
                           retention=sum(v["retained"] for v in m)/n,
                           count_psnr_frames=sum(v["scored_frames"] for v in m))
    by_route = {clip:effects(row["scores"]["methods"]) for clip,row in items.items()}
    n = sum(v["original_noisy_and_reconstructed_cc_sha_matched"] for v in items.values())
    qa = sum(len(v["replayed_native_pose_QA"]) for v in items.values())
    assert n==2700 and pooled["CC"]["near_tracks"]==1162
    assert abs(ef["post_given_pre_C"]["endpoint_px192"]-direct["mean_direct_epe_gain_px192"])<1e-9
    old = reference["mean_paired_scorable_routes"]["epe_gain_px192"]
    report = dict(analysis="paired descriptive rerender on three existing C routes, frozen controls",
        route_weight="equal", arm_means=means, pooled=pooled, by_route_effects=by_route, effects=ef,
        crossover_c_ms_then_s_ms=counts, crossover_in_scored_windows=sampled,
        scored_noisy_reused=sampled["22"]+sampled["88"], scored_counterfactual_rerenders=sampled["28"]+sampled["82"],
        all_cc_noisy_and_enhanced_sha_matches=n, native_rerender_exact_qa=qa,
        old_closed_loop_epe_gain=old, old_matched_post_gain=direct["mean_direct_epe_gain_px192"],
        arithmetic_closed_minus_matched_joint_epe=old-ef["joint"]["endpoint_px192"],
        per_route_source=[clip+".json" for clip in clips])
    (ROOT/"summary.json").write_text(json.dumps(report,indent=2)+"\n")
    msg = ["# Как выбор выдержки и восстановление меняли трекинг на одинаковом движении Go2","",
        f"На трёх зафиксированных траекториях переход от S/S к C/C даёт {f(ef['joint']['endpoint_px192'])} px по конечной ошибке ближнего трека при ширине 192. На сохранённых C-выдержках замена одного декодера даёт {f(ef['post_given_pre_C']['endpoint_px192'])} px. При неизменном C-декодере изменение выбора выдержек даёт {f(ef['pre_given_post_C']['endpoint_px192'])} px. Каждый маршрут имеет одинаковый вес.",
        "", "Первая буква обозначает выбор выдержки 2 или 8 мс перед кадром, вторая — восстановление после получения шумного изображения. S принимает IMU, контакты и состояния приводов в момент их доставки. C дополнительно принимает отправленную команду корпуса и заданные углы суставов. Во всех четырёх условиях движение робота, опубликованные команды и история доступных измерений взяты из одного и того же исходного прогона C.",
        "", "| До / после | EPE, px ↓ | PSNR, дБ ↑ | Удержание по маршрутам ↑ | Сохранилось треков |",
        "|---|---:|---:|---:|---:|"]
    for a in ARMS:
        b=means[a];g=pooled[a]
        msg.append(f"| {a} | {b['endpoint_px192']:.6f} | {b['psnr_db']:.4f} | {b['retention_fraction']:.6f} | {g['retained']}/{g['near_tracks']} |")
    msg += ["", "Знак плюс в следующей таблице означает улучшение. Разница удержания приведена в процентных пунктах.",
            "", "| Переход S → C | Выигрыш EPE, px | Выигрыш PSNR, дБ | Выигрыш удержания, п.п. |","|---|---:|---:|---:|"]
    for k,label in (("pre_given_post_S","Выдержка при декодере S"),("pre_given_post_C","Выдержка при декодере C"),
                    ("post_given_pre_S","Декодер при выдержке S"),("post_given_pre_C","Декодер при выдержке C"),
                    ("interaction_post_gain_at_C_capture_minus_at_S_capture","Изменение эффекта декодера между двумя экспополитиками"),
                    ("joint","Оба изменения вместе")):
        v=ef[k];msg.append(f"| {label} | {f(v['endpoint_px192'])} | {f(v['psnr_db'])} | {f(100*v['retention_fraction'])} |")
    msg += ["", "| Маршрут | Выигрыш EPE на выдержках C при замене декодера | Полный выигрыш на том же движении | Исходный выигрыш в замкнутом управлении |",
           "|---|---:|---:|---:|"]
    for clip,v in by_route.items():
        msg.append(f"| {clip} | {f(v['post_given_pre_C']['endpoint_px192'])} | {f(v['joint']['endpoint_px192'])} | {f(reference['by_route'][clip]['epe_gain_px192'])} |")
    msg += ["", "## Проверка воспроизведения","","| Выдержка C / S, мс | Все решения | В оцениваемых окнах |","|---|---:|---:|"]
    for k in counts:
        msg.append(f"| {k[0]} / {k[1]} | {counts[k]} | {sampled[k]} |")
    msg += ["", f"Все {n} решений C и байтовые SHA-256 восстановленных C/C совпали с записями, все хеши исходных шумных кадров также совпали. Для каждого маршрута и каждой из двух фактических выдержек независимо пересчитаны первый, средний и последний кадр этой группы. На {qa}/{qa} пробах совпали хеши и интегрированного RGB, и шумного RGB. На несовпадающих выдержках заново рассчитаны все {report['scored_counterfactual_rerenders']} затронутых оцениваемых кадров. На {report['scored_noisy_reused']} остальных использованы записанные байты обоими декодерами.",
            "", "Камера 384×216 интегрирует 24 средних точки по глобальной выдержке. Положение интерполируется линейно, ориентация SLERP по штатным позам PhysX 200 Гц. Модель камеры использует шесть горизонтальных полос изображения со штатными PCG64 SeedSequence для shot/read noise, 1 000 электронов на 8 мс и σ=3 электрона. Ключи потоков зависят также от выдержки. Для разных выдержек реализуются заданные разные шумовые выборки. Истинная геометрия обслуживает рендер и эталонную оценку.",
            "", "Во всех четырёх вариантах скорер использует 30 фиксированных окон по 12 кадров на каждый маршрут, ориентиры до 1 м, предел ошибки 2 px и отступ PSNR 8 пикселей. Опорные треки, PSNR и исходные две строки из абляции на одинаковых пикселях воспроизвелись точно. Реальные команды будущих тактов и истинные позы недоступны оптическим политикам. Измерение CPU-времени не входит в подмену вариантов. На исходных C-прогонах отсутствуют пропуски программирования затвора, для альтернативы оценивалось причинное правило при общем времени фиксации.",
            "", f"В замкнутом исходном эксперименте средний выигрыш составлял {f(old)} px. Его численное расхождение с полным сравнением на трёх фиксированных траекториях составляет {f(report['arithmetic_closed_minus_matched_joint_epe'])} px. При изменении контроллера меняются последующие траектория, измерения, моторные действия и видимость. Отдельные вклады этих изменений данным экспериментом не определены. Три ранее изученных маршрута служат исследовательской диагностикой. Для вывода о переносе эффекта на новые маршруты предназначено отдельное парное исследование.",
            "", "Покадровые выборы, проверенные хеши, знаменатели, результаты по маршрутам и сырым изображениям доступны в [summary.json](summary.json) и по маршрутам [01](sustain-01.json), [02](sustain-02.json), [03](sustain-03.json). [Исходные замкнутые прогоны](../north-star-sustained-live-v1/README.md).",""]
    (ROOT/"README.md").write_text("\n".join(msg))


if __name__ == "__main__":
    main()
