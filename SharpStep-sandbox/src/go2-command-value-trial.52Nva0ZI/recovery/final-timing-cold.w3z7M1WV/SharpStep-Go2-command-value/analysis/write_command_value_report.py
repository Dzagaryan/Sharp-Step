"""Render the verified SharpStep results into a bilingual report and manuscript tables."""

import argparse
from itertools import product
import json
from pathlib import Path
from statistics import mean, quantiles
import textwrap


SENSOR = "kinematic_sensor_residual"
JOINT = "kinematic_joint_residual"
CASES = {"200Hz-wait0": ("200 Hz, no delay", "200 Гц, без задержки"),
         "50Hz_20ms-wait0": ("50 Hz, 20 ms delay", "50 Гц, задержка 20 мс"),
         "10Hz_delay50-wait0": ("10 Hz, 50 ms delay", "10 Гц, задержка 50 мс"),
         "10Hz_offset5-wait0": ("10 Hz, 20 ms delay, +5 ms timestamp offset", "10 Гц, задержка 20 мс, смещение меток +5 мс"),
         "10Hz_noise25-wait0": ("10 Hz, 20 ms delay, noise at 0.25 training SD", "10 Гц, задержка 20 мс, шум 0,25 СКО IMU на обучении"),
         "10Hz_loss-wait0": ("10 Hz, 20 ms delay, 10% random loss and 0.3 s outage", "10 Гц, задержка 20 мс, 10% случайных потерь и разрыв 0,3 с")}
CONTROLS = (
    ("joint_targets_vs_sensors", "Fresh joint targets vs. sensors", "Актуальные задания против варианта с датчиками"),
    ("body_vs_sensors", "Body command vs. sensors", "Команда корпуса против варианта с датчиками"),
    ("body_and_joint_vs_sensors", "Body command and joint targets vs. sensors", "Команда корпуса и задания против варианта с датчиками"),
    ("joint_targets_vs_joint_delayed_20ms", "Fresh vs. +20 ms targets", "Актуальные задания против задержки +20 мс"),
    ("joint_targets_vs_joint_delayed_60ms", "Fresh vs. +60 ms targets", "Актуальные задания против задержки +60 мс"),
    ("joint_targets_vs_joint_delayed_1000ms", "Fresh vs. +1000 ms targets", "Актуальные задания против задержки +1000 мс"),
    ("joint_targets_vs_joint_wrong_onset", "Fresh vs. different maneuver onset", "Актуальные задания против другого времени начала манёвра"),
)


def read(path):
    return json.loads(path.read_text())


def table(headers, rows):
    head = [" | ".join(headers), " | ".join("-" * min(len(cell), 15) for cell in headers)]
    return "\n".join(head + [" | ".join(map(str, row)) for row in rows])


def contrast(row, scale=1):
    if row is None:
        return "—"
    if not row["paired_interval_95"]:
        return f"{scale * row['mean_improvement']:+.4f} (n={row['seed_count']})"
    lo, hi = row["paired_interval_95"]
    return f"{scale * row['mean_improvement']:+.4f} [{scale * lo:+.4f}, {scale * hi:+.4f}]"


def bounds(row, scale=1):
    return f"{scale * row['estimate']:+.4f} [{scale * row['lower']:+.4f}, {scale * row['upper']:+.4f}]"


def stress_endpoint(scenes, scene):
    return scenes[scene]["onsets"].get("joint_targets_vs_sensors", {}).get("endpoint_px_at_192")


def endpoint_with_coverage(row):
    if row is None:
        return "—"
    estimate = contrast(row)
    return f"{estimate} (n={row['seed_count']})" if row["paired_interval_95"] is not None else estimate


def section(title, body):
    return f"{title}\n\n{body.strip()}\n"


def fixed_policies(frontier):
    names = {"immediate": 0, "fixed_wait": 25}
    return sorted((names[name] if name in names else int(name.removeprefix("wait_").removesuffix("ms")), name)
                  for name in frontier.get("matched_wait", {}))


def immediate_means(frontier):
    policies = frontier["policies"]
    return [policies[f"{mode}/immediate"]["mean"] for mode in (SENSOR, JOINT)]


def report_primary(lang, summary, frontier):
    if "status" in frontier:
        missing = ", ".join(map(str, frontier["missing_seeds"]))
        return (f"The frozen protocol withholds the primary verdict because seeds {missing} had no eligible nearby tracking windows."
                if lang == 0 else
                f"Зафиксированный протокол не допускает первичный вывод, поскольку в прогонах {missing} не оказалось пригодных близких треков.")
    states = {"confirmed": "подтверждён", "ruled out within the tested conditions": "исключён в проверенных условиях",
              "inconclusive": "остался неопределённым"}
    latency, error = summary["latency_outcome"], summary["same_wait_tracking_outcome"]
    sensor, joint = immediate_means(frontier)
    sensor_qualified = frontier["policies"][f"{SENSOR}/immediate"]["quality"] == "confirmed_quality"
    psnr = (sensor["psnr_db"], joint["psnr_db"])
    tracking = (sensor["endpoint_px_at_192"], joint["endpoint_px_at_192"])
    p95 = (sensor["per_seed_p95_ms"], joint["per_seed_p95_ms"])
    upper = frontier["optimistic_latency_gain_upper_ms"]
    lower = frontier["conservative_latency_gain_lower_ms"]
    lower = f"{lower:+.3f}" if lower is not None else "—"
    upper = f"{upper:+.3f}" if upper is not None else "—"
    if lang == 0:
        lead = (f"A latency gain of at least 5 ms was {latency}. A tracking gain of at least 0.020 px at the same wait was {error}.\n"
                f"When both process immediately, mean per-seed p95 was {p95[0]:.3f} vs. {p95[1]:.3f} ms, "
                f"endpoint error was {tracking[0]:.4f} vs. {tracking[1]:.4f} px at width 192, and PSNR was "
                f"{psnr[0]:.3f} vs. {psnr[1]:.3f} dB (sensors first, joint targets second).\n"
                f"The conservative lower and optimistic upper bounds on latency gain are {lower} and {upper} ms. "
                "A dash indicates that the qualifying comparison needed for that bound was unavailable. "
                "A separate workload used the GPU during timing. The measured delay describes this shared-GPU run. "
                "A supplementary immediate-output replay alternates which arm executes first on consecutive frames.")
        headers = ("Wait (ms)", "Tracking improvement (px at 192)", "Retention loss (pp)", "PSNR loss (dB)", "p95 loss (ms)")
        if sensor_qualified:
            lead += (" The immediate sensor-only policy met all quality margins against the 25 ms sensor-only reference. "
                     "This leaves little waiting time for adding commands to save.")
    else:
        lead = (f"Выигрыш по задержке от 5 мс {states[latency]}. Выигрыш по трекингу от 0.020 пикселя при том же ожидании {states[error]}.\n"
                f"Когда оба варианта начинают обработку сразу, средняя p95 по прогонам составила {p95[0]:.3f} и {p95[1]:.3f} мс, "
                f"ошибка конца трека — {tracking[0]:.4f} и {tracking[1]:.4f} пикселя при ширине 192, а PSNR — "
                f"{psnr[0]:.3f} и {psnr[1]:.3f} дБ (сначала датчики, затем добавление заданий суставов).\n"
                f"Консервативная нижняя и оптимистичная верхняя границы выигрыша по задержке — {lower} и {upper} мс. "
                "Прочерк означает, что для этой границы не было сравнения с подтверждённым качеством. "
                "Во время замера видеокарта обслуживала ещё одну нагрузку. Измеренная задержка относится к этому совместному режиму. "
                "В отдельной проверке немедленной обработки порядок запуска двух вариантов чередуется на последовательных кадрах.")
        headers = ("Ожидание (мс)", "Выигрыш трекинга (пикселя при 192)", "Потеря треков (п.п.)", "Потеря PSNR (дБ)", "Потеря p95 (мс)")
        if sensor_qualified:
            lead += (" Немедленная обработка по датчикам уложилась во все допустимые отклонения качества от эталона с ожиданием 25 мс. "
                     "Поэтому добавление команд оставляет мало возможностей сэкономить время ожидания.")
    rows = []
    for wait, name in fixed_policies(frontier):
        arm = frontier["matched_wait"][name]
        rows.append((wait, bounds(arm["endpoint_px_at_192"]), bounds(arm["retention"], 100),
                     bounds(arm["psnr_db"]), bounds(arm["per_seed_p95_ms"])))
    return lead + "\n\n" + table(headers, rows)


def report_onset_availability(lang, clock):
    def mean(metric):
        return clock[metric]["equal_seed_mean"]

    stale_imu = 100 * mean("before_post_onset_imu")
    stale_stance = 100 * mean("before_post_onset_stance")
    imu_age, stance_age, joint_age = (mean(f"{name}_age_ms") for name in ("imu", "stance", "joint_target"))
    if lang == 0:
        return (f"At immediate processing, the onset command had arrived before any post-onset IMU sample for {stale_imu:.1f}% of "
                f"onset frame observations. At frame readiness, the stance stream still lacked a post-onset sample in {stale_stance:.1f}% of "
                f"observations. The latest IMU, stance and joint-target data were {imu_age:.1f}, {stance_age:.1f} and {joint_age:.1f} ms old on "
                "average across runs. The clock measures availability. Useful motion information depends on the robot's response. "
                "Every IMU stress case retained the same stance stream at 100 Hz with a 5 ms delivery delay. "
                "The effect of slower or missing stance measurements remains open.")
    return (f"При немедленной обработке команда уже была доступна до первого измерения IMU, сделанного с начала манёвра, "
            f"в {stale_imu:.1f}% наблюдений кадров. К моменту готовности кадра данные кинематики опорных лап с начала манёвра "
            f"ещё не поступили в {stale_stance:.1f}% наблюдений. Средний по прогонам "
            f"возраст последних данных IMU, опорных лап и заданий суставов составил {imu_age:.1f}, {stance_age:.1f} и {joint_age:.1f} мс. "
            "Здесь измеряется доступность данных. Полезность этих данных для оценки движения зависит от реакции робота. "
            "Во всех стресс-тестах IMU данные опорных лап поступали с частотой 100 Гц и задержкой 5 мс. "
            "Эффект более редких или отсутствующих данных опорных лап остаётся открытым вопросом.")


def report_onset_strata(lang, results):
    early, late, interaction = (contrast(results[group]) for group in ("before_post_onset_imu", "after_post_onset_imu", "before_minus_after"))
    if lang == 0:
        return (f"The descriptive near-landmark gain from fresh joint targets was {early} px before and {late} px after the first "
                f"post-onset IMU packet arrived. The same-run difference in these gains was {interaction} px, at native width 384. "
                "Timing groups contain different frames. Within each group, both restoration methods used the same frames.")
    return (f"Описательная оценка выигрыша по близким ориентирам от актуальных заданий суставов составила {early} пикселя до и "
            f"{late} пикселя после получения первого пакета IMU, измеренного с начала манёвра. Разность выигрышей внутри тех же прогонов "
            f"составила {interaction} пикселя при исходной ширине 384. В двух группах разные кадры. Внутри группы оба метода оценивались на одних кадрах.")


def report_image_headroom(lang, panels):
    labels = (("rolling_only", "Rolling shutter", "Построчное считывание"),
              ("combined", "Blur and rolling shutter", "Смаз и построчное считывание"))
    scenes = (("covered", "Covered", "Крытая сцена"), ("obstacles", "Obstacles", "Сцена с препятствиями"))
    arms = (("truth_pose_fixed_depth", "Exact pose, fixed depth", "Точная поза, фиксированная глубина"),
            ("truth_pose_truth_depth", "Exact pose and depth", "Точные поза и глубина"))
    rows = []
    for variant, *variant_labels in labels:
        for scene, *scene_labels in scenes:
            if scene not in panels[variant]:
                continue
            for arm, *arm_labels in arms:
                gain = panels[variant][scene][arm]
                rows.append((variant_labels[lang], scene_labels[lang], arm_labels[lang],
                             contrast(gain.get("near_geometry_px")), contrast(gain.get("psnr_db"))))
    if lang == 0:
        return ("The exact-pose image comparison uses the prespecified headroom runs, scoring maneuver-onset frames and sampled "
                "steady frames. Gains are relative to estimated pose with fixed depth, with a shared image checkpoint. Intervals are "
                "pointwise 95% paired intervals across runs.\n\n"
                + table(("Degradation", "Scene", "Guidance", "Near landmark gain (native px)", "PSNR gain (dB)"), rows))
    return ("В сравнении изображений с точной позой использованы заранее выбранные прогоны, кадры начала манёвров и выборка кадров "
            "равномерного движения. Выигрыш измерен относительно оценённой позы и фиксированной глубины. Веса нейросети одинаковы. "
            "Для каждого сравнения приведён отдельный 95%-й парный интервал по прогонам.\n\n"
            + table(("Искажение", "Сцена", "Подсказка", "Выигрыш по близким ориентирам (пиксели)", "Выигрыш PSNR (дБ)"), rows))


def report_secondary(lang, interventions, stress, summary):
    nominal = interventions["cases"]["10Hz_20ms-wait0"]
    near = nominal["covered"]["onsets"]
    gains = [(labels[lang], contrast(near.get(key, {}).get("near_geometry_px")),
              contrast(near.get(key, {}).get("endpoint_px_at_192"))) for key, *labels in CONTROLS]
    stress_rows = []
    stress_tracks = []
    for case, scenes in stress["cases"].items():
        covered = scenes["covered"]["onsets"].get("joint_targets_vs_sensors", {})
        obstacles = scenes["obstacles"]["onsets"].get("joint_targets_vs_sensors", {})
        stress_rows.append((CASES[case][lang], contrast(covered.get("geometry_px")), contrast(obstacles.get("geometry_px"))))
        stress_tracks.append((CASES[case][lang], endpoint_with_coverage(stress_endpoint(scenes, "covered")),
                              endpoint_with_coverage(stress_endpoint(scenes, "obstacles"))))
    oracle = summary["exact_pose_depth_headroom_primary_tracking"]
    oracle_text = contrast(oracle)
    motion = near.get("joint_targets_vs_sensors", {})
    translation = contrast(motion.get("translation_rmse_mm"))
    rotation = contrast(motion.get("rotation_vector_rmse_deg"))
    extra = [(f"{label[lang]}", contrast(nominal["covered"][label[2]].get("joint_targets_vs_sensors", {}).get("near_geometry_px")))
             for label in (("Turn", "Поворот", "turn"), ("Braking", "Торможение", "braking"),
                           ("Acceleration", "Разгон", "acceleration"), ("Steady", "Равномерное движение", "steady"))]
    ages = nominal["covered"]["by_reported_imu_age_ms"]
    extra.extend((label, contrast(ages[key].get("joint_targets_vs_sensors", {}).get("near_geometry_px")))
                 for key, label in (("less_than_30", "<30"), ("30_to_70", "30–<70"), ("70_or_more", "≥70")))
    matching = summary["wrong_onset_pair_audit"]
    shifts = (matching["earlier_onset_donors"], matching["later_onset_donors"], matching["median_absolute_onset_shift_ms"])
    coverage = []
    for name in ("turn", "braking", "acceleration"):
        counts = matching["by_maneuver"].get(name, {})
        coverage.append(f"{counts.get('paired', 0)}/{sum(counts.values())}")
    timing = report_onset_availability(lang, summary["onset_availability_primary_case"])
    timing_strata = report_onset_strata(lang, summary["onset_information_near_geometry"])
    image_panels = summary.get("oracle_image_paired_gains")
    image_headroom = report_image_headroom(lang, image_panels) + "\n\n" if image_panels else ""
    if lang == 0:
        return (f"The table shows paired improvements at maneuver onset in the covered scene. Positive values favor the named command "
                f"variant. These secondary intervals quantify uncertainty for individual contrasts. {summary['paired_wrong_onset_events']} "
                f"maneuver events had a qualifying wrong-onset donor and {summary['events_without_donor']} had none. "
                f"The donor started earlier in {shifts[0]} pairs and later in {shifts[1]}. The median absolute offset was {shifts[2]:.0f} ms. "
                f"Coverage was {coverage[0]} for turns, {coverage[1]} for braking and {coverage[2]} for acceleration. "
                "The donor contrast describes matched events. Replacing a command stream also changes the donor's gait phase and joint-target values.\n\n"
                + table(("Contrast", "Near landmark alignment (384 px width)", "12-frame endpoint (192 px width)"), gains)
                + f"\n\nFresh joint targets changed translation error by {translation} mm and rotation error by {rotation} degrees. "
                "Positive values indicate less pose error over the shutter span. These motion estimates and the image metrics measure different outcomes."
                + f"\n\n{timing} {timing_strata}"
                + f"\n\nExact pose and depth gave a tracking improvement of {oracle_text} px at width 192 on the covered headroom subset. "
                "This is the improvement available through the tested restoration pipeline on those tracks.\n\n"
                + image_headroom
                + table(("Maneuver or reported IMU age (ms)", "Near landmark alignment gain (384 px width)"), extra)
                + "\n\n" + table(("IMU condition", "Covered scene geometry gain (px)", "Obstacle scene geometry gain (px)"), stress_rows)
                + "\n\nThe next table shows 12-frame endpoint gains from fresh joint targets at maneuver onset. Both arms process immediately. "
                "The count n is the number of independent runs with eligible near tracks in that scene. These pointwise 95% intervals describe "
                "each comparison. The simultaneous primary decision applies to the nominal sensor condition.\n\n"
                + table(("IMU condition", "Covered scene tracking gain (px at width 192)",
                         "Obstacle scene tracking gain (px at width 192)"), stress_tracks))
    return (f"В таблице приведён парный выигрыш на начале манёвров в крытой сцене. Положительное значение в пользу указанного "
            f"варианта. Вторичные интервалы оценивают неопределённость отдельных сравнений. Для {summary['paired_wrong_onset_events']} "
            f"манёвров нашёлся подходящий донор с другим временем начала, для {summary['events_without_donor']} — нет. "
            f"Донор начинал движение раньше в {shifts[0]} парах и позже в {shifts[1]}. Медианное абсолютное смещение составило {shifts[2]:.0f} мс. "
            f"Покрытие составило {coverage[0]} для поворотов, {coverage[1]} для торможения и {coverage[2]} для разгона. "
            "Результат с донором относится к сопоставленным событиям. При замене потока команд также меняются фаза шага и заданные положения суставов.\n\n"
            + table(("Сравнение", "Положение близких ориентиров (ширина 384)", "Ошибка конца 12-кадрового трека (ширина 192)"), gains)
            + f"\n\nС актуальными заданиями суставов выигрыш по оценке смещения составил {translation} мм, а по оценке поворота — {rotation}°. "
            "Положительное значение означает меньшую ошибку позы за время съёмки кадра. Оценка движения и метрики изображения измеряют разные результаты."
            + f"\n\n{timing} {timing_strata}"
            + f"\n\nТочная поза и глубина дали выигрыш трекинга {oracle_text} пикселя при ширине 192 на подвыборке крытой сцены. "
            "Эта величина показывает доступный запас улучшения через проверенную систему на этих треках.\n\n"
            + image_headroom
            + table(("Манёвр или возраст IMU по метке времени (мс)", "Выигрыш по близким ориентирам (ширина 384)"), extra)
            + "\n\n" + table(("Режим IMU", "Выигрыш геометрии в крытой сцене (пикселя)", "Выигрыш геометрии в сцене с препятствиями (пикселя)"), stress_rows)
            + "\n\nВ следующей таблице показан выигрыш по ошибке конца 12-кадрового трека от актуальных заданий суставов в начале манёвров. "
            "Оба варианта обрабатывают кадры сразу. Число n — количество независимых прогонов с пригодными близкими треками в соответствующей сцене. "
            "95%-е интервалы характеризуют каждое сравнение по отдельности. Основной вывод с одновременными интервалами относится к исходному режиму датчиков.\n\n"
            + table(("Режим IMU", "Выигрыш трекинга в крытой сцене (пиксели при ширине 192)",
                     "Выигрыш трекинга в сцене с препятствиями (пиксели при ширине 192)"), stress_tracks))


def grandtour_contrasts(grandtour):
    conditions = grandtour["cases"]["10Hz_20ms"]
    result = {}
    for group in ("all", "recent_command_change"):
        rows = {name: mission[group]["angular_spread_mae_deg"] for name, mission in conditions.items()}
        for baseline in ("sensors", "plus_60ms", "plus_1000ms"):
            deltas = {mission: values[baseline] - values["fresh"] for mission, values in rows.items()}
            draws = [mean(sample) for sample in product(deltas.values(), repeat=len(deltas))]
            cutpoints = quantiles(draws, n=40, method="inclusive")
            result[f"{group}:{baseline}_minus_fresh"] = {
                "mean_deg": mean(deltas.values()), "descriptive_interval_deg": [cutpoints[0], cutpoints[-1]],
                "mission_deltas_deg": deltas, "resamples": len(draws)}
    return result


def report_transfer(lang, transfer, grandtour):
    conditions = grandtour["cases"]["10Hz_20ms"]
    reference, fresh, delay = (mean(mission["all"]["angular_spread_mae_deg"][arm] for mission in conditions.values())
                               for arm in ("sensors", "fresh", "plus_60ms"))
    intervals = grandtour_contrasts(grandtour)

    def show(name):
        row = intervals[name]
        lo, hi = row["descriptive_interval_deg"]
        return f"{row['mean_deg']:+.6f}° [{lo:+.6f}, {hi:+.6f}]"

    cue = show("all:sensors_minus_fresh")
    timing = show("recent_command_change:plus_60ms_minus_fresh")
    replay = transfer["10Hz_20ms-wait0"]
    frame_count = replay["guided_" + SENSOR]["frames"]
    s, j = (replay["guided_" + mode]["mean_psnr_db"] for mode in (SENSOR, JOINT))
    if lang == 0:
        return (f"Mitsuba produced {frame_count} matched frame sets with different geometry, materials and lighting. "
                f"Immediate sensor and joint guidance scored {s:.3f} and {j:.3f} dB. Two of three development seeds supplied eligible nearby "
                f"12-frame tracks. This check tests transfer across rendering models. On four GrandTour ANYmal missions, the mean angular spread error was "
                f"{reference:.5f} degrees with sensors, {fresh:.5f} with timestamped body commands, and {delay:.5f} with an extra 60 ms delay. "
                f"The paired error reduction from adding commands was {cue}. Near recorded command changes, the advantage of fresh over 60 ms-delayed commands "
                f"was {timing}. These descriptive 95% intervals resample complete missions. "
                "The real data support a motion check and a modeled-delay sensitivity test. Camera-to-estimator arrival times, issued joint targets, "
                "sharp reference frames, physical restoration latency, and full SLAM performance remain unverified.\n\n"
                "For physical validation, calibrate camera-to-IMU pose and clock offset. Use repeated trigger events to measure synchronization error and drift. "
                "Record actual per-frame exposure, readout time and direction, and dropped frames. Log command issue and application, packet sampling and arrival "
                "for the IMU and stance streams, and decoded-frame and restored-output timestamps. Report both capture-to-output and decoded-frame-to-output delay.\n\n"
                "Record textured near and far targets during repeated steady runs, turns, acceleration, and braking. Use a synchronized, geometrically registered "
                "short-exposure reference or independently measured landmark positions. Replay both branches on the same raw video and native-rate telemetry, then "
                "measure live processing on the target computer. Use a separate physical pilot to choose coverage, sample size, latency limits and quality thresholds "
                "before evaluating new runs.")
    return (f"Mitsuba сгенерировал {frame_count} парных наборов кадров с другой геометрией, материалами и освещением. При обработке без "
            f"ожидания варианты с датчиками и с заданиями получили {s:.3f} и {j:.3f} дБ. Пригодные близкие 12-кадровые треки были в двух из трёх "
            f"прогонов разработки. Это проверка переноса между моделями рендеринга. По четырём маршрутам ANYmal из GrandTour средняя ошибка "
            f"углового размаха составила {reference:.5f}° по датчикам, {fresh:.5f}° с командами корпуса и {delay:.5f}° при дополнительной задержке 60 мс. "
            f"Парное снижение ошибки от добавления команд составило {cue}. Вблизи зарегистрированных изменений команд преимущество свежих команд "
            f"над задержанными на 60 мс составило {timing}. Эти описательные 95%-е интервалы рассчитаны по целым маршрутам. "
            "Реальные записи позволяют проверить оценку движения и чувствительность к моделируемой задержке. Время доставки кадров в оценщик, "
            "выданные задания суставов, резкие эталонные кадры, задержка восстановления на роботе и работа полного SLAM пока не проверены.\n\n"
            "Для физической проверки откалибруйте взаимное положение камеры и IMU и смещение их часов. По повторным импульсам синхронизации измерьте ошибку и дрейф часов. "
            "Запишите фактическую выдержку каждого кадра, время и направление считывания строк и пропуски кадров. Запишите моменты выдачи и применения команд, измерения "
            "и доставки пакетов IMU и данных опорных лап, готовности декодированных кадров и выдачи восстановленных изображений. Измерьте задержку от съёмки до выдачи "
            "и отдельно от готовности декодированного кадра до выдачи.\n\n"
            "Используйте текстурные мишени на близких и дальних расстояниях при повторных прогонах с равномерным движением, поворотами, разгоном и торможением. "
            "В качестве эталона используйте синхронную камеру с короткой выдержкой, изображение которой геометрически совмещено с рабочей камерой, или независимо измеренные "
            "положения ориентиров. Сравните оба варианта на одних кадрах и телеметрии с исходной частотой. Затем измерьте задержку живой обработки на целевом компьютере. "
            "По отдельному физическому пилоту зафиксируйте требования к покрытию, число прогонов, пределы задержки и пороги качества до проверки на новых прогонах.")


def interpretation(lang, summary):
    latency, tracking = summary["latency_outcome"], summary["same_wait_tracking_outcome"]
    oracle = summary["exact_pose_depth_headroom_primary_tracking"]
    positive = ("The independent comparison supports a practical gain under the tested sensing, scene, model and timing conditions.",
                "Независимое сравнение подтверждает практический выигрыш при проверенных датчиках, сцене, модели и условиях задержки.")
    bounded = ("The study places a practical bound on the useful effect for this camera task and policy family. "
               "The exact-pose-and-depth test shows room for a useful tracking improvement.",
               "Исследование ограничивает практически полезный эффект для этой задачи зрения и семейства политик. "
               "Точные поза и глубина показывают, что задача оставляла запас для практического улучшения трекинга.")
    unresolved = ("Interpret each bound within the tested conditions. The comparison leaves uncertainty about the size of some useful effects "
                  "or about the available tracking headroom. Higher-resolution checkpoints, faster or slower contacts, and different "
                  "fields of view could change both quantities.",
                  "Каждая граница относится к проверенным условиям. Для части полезных эффектов или для доступного запаса по трекингу "
                  "остаётся неопределённость. Модели для более высокого разрешения, другая частота контактов и другой угол обзора могут "
                  "изменить обе величины.")
    if "confirmed" in (latency, tracking):
        return positive[lang]
    interval = oracle["paired_interval_95"] if oracle else None
    if latency == tracking == "ruled out within the tested conditions":
        if interval and interval[0] >= .020:
            return bounded[lang]
        if interval and interval[1] < .020:
            return ("Both practical gains were excluded for the nominal shutter and the tested policies. The upper bound from exact pose "
                    "and depth also fell below 0.020 px in the headroom subset."
                    if lang == 0 else
                    "Оба практических выигрыша исключены при исходных настройках съёмки и проверенных политиках. Верхняя граница выигрыша "
                    "с точной позой и глубиной также оказалась ниже 0.020 пикселя на подвыборке для оценки запаса.")
        return ("Both practical gains were excluded for the nominal shutter and the tested policies. "
                "The exact-pose-and-depth comparison still leaves uncertainty about the available tracking headroom at this shutter setting."
                if lang == 0 else
                "Оба практических выигрыша исключены при исходных настройках съёмки и проверенных политиках. "
                "Сравнение с точной позой и глубиной оставляет неопределённость в доступном запасе трекинга при этих настройках съёмки.")
    return unresolved[lang]


def report_scene_context(lang, scenes):
    cover, obstacles = (scenes[name] for name in ("covered", "obstacles"))
    near = [100 * group["median_clip_near_visible_fraction"] for group in (cover, obstacles)]
    motion = [group["median_clip_rolling_displacement_p95_px"] for group in (cover, obstacles)]
    if lang == 0:
        return (f"The median clip had {near[0]:.1f}% of its visible pixels within 1 m in the covered scene and {near[1]:.1f}% in the obstacle scene. "
                f"Across clips, the median p95 displacement from rolling shutter was {motion[0]:.2f} and {motion[1]:.2f} px at native width 384. "
                "These measurements describe the degradation before restoration.")
    return (f"Медианная доля видимых пикселей на расстоянии до 1 м составила {near[0]:.1f}% в крытой сцене и {near[1]:.1f}% в сцене с препятствиями. "
            f"Медиана p95 смещения от построчного считывания по клипам составила {motion[0]:.2f} и {motion[1]:.2f} пикселя при исходной ширине 384. "
            "Эти измерения характеризуют искажения до восстановления.")


def write_report(destination, summary, frontier, interventions, stress, transfer, grandtour):
    common = (summary["independent_seed_count"], summary["clips"], summary["matched_frame_sets"],
              summary["primary_sharp_trackable_points"], summary["causal_pose_checks"], len(summary["attrition"]),
              summary["causal_wait_policy_checks"])
    audited = summary["reference_coverage_seed_count"]
    discrepancies = summary["reference_coverage_difference_count"]
    timings = summary["verified_fixed_wait_frame_timings"]
    onset = summary["turn_onset_causality"]
    onset_notes = ("", "")
    if onset:
        onset_notes = (f" The separate audit at turn onset verified {onset['pose_checks']:,} pose estimates and "
                       f"{onset['wait_policy_checks']:,} wait decisions using only data delivered in time.",
                       f" Отдельный аудит в начале поворотов проверил {onset['pose_checks']:,} оценок позы и "
                       f"{onset['wait_policy_checks']:,} решений об ожидании по данным, доступным к моменту решения.")
    intros = (
        f"The study measures how much controller timing adds to a causal post-capture video restoration pipeline. Both branches use the same "
        f"current and two preceding frames, IMU, stance data, image network, and waiting options. The independent test scored {common[0]} seeds, "
        f"{common[1]} matched clips and {common[2]} frame sets at 384×216 and 30 FPS in covered and obstacle scenes. "
        f"The primary endpoint included {common[3]} nearby feature tracks that survived in the sharp reference. "
        f"A separate audit using the sharp images covered {audited} runs. Its per-run track counts differed from scoring in {discrepancies} runs. "
        f"We independently replayed the queue for all {timings:,} fixed-wait frame timings. "
        f"We audited {common[4]} causal pose estimates and {common[6]} decisions about waiting. The number of seeds with missing profiles was {common[5]}. "
        "The practical margins and sample size were fixed before acquisition. A sign correction for the matched-wait quality safeguards was recorded before any independent frames or scores were examined."
        + onset_notes[0],
        f"Исследование измеряет вклад времени команды контроллера в каузальное восстановление видео после съёмки. Оба варианта используют "
        f"одни и те же текущий и два предыдущих кадра, IMU, кинематику опорных лап, сеть и варианты ожидания. Независимый тест охватил {common[0]} прогонов, "
        f"{common[1]} парных клипов и {common[2]} наборов кадров при 384×216 и 30 кадрах/с в крытых сценах и сценах с препятствиями. "
        f"Для первичной метрики были пригодны {common[3]} близких треков резкого эталона. "
        f"Отдельная проверка по резким кадрам охватила {audited} прогонов. Число треков отличалось от основного расчёта в {discrepancies} прогонах. "
        f"Отдельно воспроизвели расчёт очереди для всех {timings:,} замеров при фиксированном ожидании. "
        f"Мы проверили каузальность {common[4]} оценок позы и {common[6]} решений об ожидании. Число прогонов с отсутствующими профилями движения составило {common[5]}. "
        "Практические пороги и размер выборки зафиксировали до записи. Поправку знаков в проверке качества при равном ожидании задокументировали до просмотра независимых кадров или результатов."
        + onset_notes[1],
    )
    titles = (("SharpStep Go2 command-value study", "Scope and data", "Independent result", "Mechanism, headroom and stress tests",
               "Transfer and physical evidence", "Scientific interpretation"),
              ("Исследование SharpStep на Go2 о вкладе команд", "Объём работы и данные", "Независимый результат",
               "Механизм, запас и стресс-тесты", "Перенос и физические данные", "Научная интерпретация"))
    parts = []
    for lang, headers in enumerate(titles):
        context = report_scene_context(lang, summary["rendered_scene_context"])
        parts.append("\n".join((headers[0], section(headers[1], intros[lang] + "\n\n" + context),
                                section(headers[2], report_primary(lang, summary, frontier)),
                                section(headers[3], report_secondary(lang, interventions, stress, summary)),
                                section(headers[4], report_transfer(lang, transfer, grandtour)),
                                section(headers[5], interpretation(lang, summary)))))
    destination.write_text("\n\n".join(parts) + "\n")


def write_manuscript(folder, summary, frontier, interventions, stress):
    abstract = (f"In the independent evaluation across {summary['independent_seed_count']} new seeds, the minimum "
                f"latency gain was {summary['latency_outcome']}, and the minimum tracking gain under matched wait was "
                f"{summary['same_wait_tracking_outcome']}.")
    if "status" in frontier:
        abstract = "The independent primary decision was withheld under the preregistered coverage rule."
    (folder / "abstract-result.generated.tex").write_text(abstract + "\n")
    lines = [r"\subsection{Preregistered tracking and latency test}", "", textwrap.fill(abstract, width=100), ""]
    lines += [f"The independent dataset contains {summary['clips']} clips and {summary['matched_frame_sets']:,} "
              f"matched frame sets from {summary['independent_seed_count']} seeds. The primary analysis had "
              f"{summary['primary_sharp_trackable_points']:,} nearby sharp-reference tracks.", ""]
    lines += [report_scene_context(0, summary["rendered_scene_context"]).replace("%", r"\%"), ""]
    if "status" not in frontier:
        sensor, joint = immediate_means(frontier)

        def stacked_bounds(row, scale=1):
            value = f"{scale * row['estimate']:+.4f}"
            interval = f"[{scale * row['lower']:+.4f}, {scale * row['upper']:+.4f}]"
            return rf"\shortstack[r]{{{value} \\ {{{interval}}}}}"

        lines += [f"For immediate output, the sensor and joint-target arms had tracking errors of "
                  f"{sensor['endpoint_px_at_192']:.4f} and {joint['endpoint_px_at_192']:.4f} px at normalized width 192, "
                  f"PSNR of {sensor['psnr_db']:.3f} and {joint['psnr_db']:.3f} dB, and mean per-seed p95 latency "
                  f"of {sensor['per_seed_p95_ms']:.3f} and {joint['per_seed_p95_ms']:.3f} ms, respectively."]
        if frontier["policies"][f"{SENSOR}/immediate"]["quality"] == "confirmed_quality":
            lines.append("The immediate sensor-only policy met every quality margin against the 25 ms sensor reference. "
                         "A command-assisted speedup must therefore improve on that already fast policy.")
        for qualifier, key in (("conservative lower", "conservative_latency_gain_lower_ms"),
                               ("optimistic upper", "optimistic_latency_gain_upper_ms")):
            bound = frontier[key]
            if bound is not None:
                lines.append(f"The {qualifier} bound on the quality-qualified latency gain was {bound:+.3f} ms.")
            else:
                lines.append(f"The {qualifier} bound on latency gain was unavailable under the policy quality checks.")
        lines += ["", r"\begin{table}[ht]", r"\centering\small", r"\begin{tabular}{rrrrr}", r"\toprule",
                  r"Wait & Endpoint gain & Track loss & PSNR loss & p95 loss \\",
                  r"(ms) & (px at width 192) & (pp) & (dB) & (ms) \\", r"\midrule"]
        for wait, name in fixed_policies(frontier):
            arm = frontier["matched_wait"][name]
            lines.append(" & ".join((str(wait), stacked_bounds(arm["endpoint_px_at_192"]), stacked_bounds(arm["retention"], 100),
                                    stacked_bounds(arm["psnr_db"]), stacked_bounds(arm["per_seed_p95_ms"]))) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}",
                  r"\caption{Simultaneous 95\% paired intervals for the matched-wait joint-target comparison.}", r"\end{table}"]
    else:
        seeds = ", ".join(map(str, frontier["missing_seeds"]))
        lines += [f"The primary comparison lacked eligible nearby reference tracks in seeds {seeds}."]

    def interval(row):
        return contrast(row) if row is not None else r"\textemdash{}"

    def table_interval(row, include_count=False):
        if row is None or row["paired_interval_95"] is None:
            return interval(row)
        lo, hi = row["paired_interval_95"]
        count = f" ($n={row['seed_count']}$)" if include_count else ""
        return rf"\shortstack[r]{{{row['mean_improvement']:+.4f}{count} \\ {{[{lo:+.4f}, {hi:+.4f}]}}}}"

    near = interventions["cases"]["10Hz_20ms-wait0"]["covered"]["onsets"]
    fresh = near.get("joint_targets_vs_sensors", {})
    oracle = interval(summary["exact_pose_depth_headroom_primary_tracking"])
    shift = summary["wrong_onset_pair_audit"]["median_absolute_onset_shift_ms"]
    timing = report_onset_availability(0, summary["onset_availability_primary_case"]).replace("%", r"\%")
    timing_strata = report_onset_strata(0, summary["onset_information_near_geometry"])
    image_panels = summary.get("oracle_image_paired_gains")
    image_headroom = ""
    if image_panels:
        covered, obstacles = (image_panels["combined"].get(scene, {}).get("truth_pose_truth_depth", {})
                              for scene in ("covered", "obstacles"))
        image_headroom = (f" In the paired image comparison of the prespecified subset, exact pose and depth changed "
                          f"near-landmark error by {interval(covered.get('near_geometry_px'))} px in the covered scene and "
                          f"{interval(obstacles.get('near_geometry_px'))} px in the obstacle scene at width 384. "
                          f"The corresponding PSNR gains were {interval(covered.get('psnr_db'))} and "
                          f"{interval(obstacles.get('psnr_db'))} dB. Positive changes favor exact guidance. The image intervals are "
                          r"pointwise 95\% paired intervals over independent runs and include maneuver-onset and sampled steady frames.")
    lines += ["", r"\subsection{Command inputs, timing controls, and headroom}", "",
              f"At maneuver onset, fresh joint targets changed the pose error by {interval(fresh.get('translation_rmse_mm'))} mm "
              f"in translation and {interval(fresh.get('rotation_vector_rmse_deg'))} degrees in rotation. Positive values indicate "
              f"smaller errors. The wrong-onset intervention had {summary['paired_wrong_onset_events']} qualifying event pairs "
              f"and {summary['events_without_donor']} events without a qualifying donor. The median absolute "
              f"onset shift was {shift:.0f} ms. The donor comparison is conditional on matching. The donor stream "
              "can also differ in gait phase and joint-target values.", "",
              timing, timing_strata, "",
              f"The capped endpoint error improvement with exact pose and depth was {oracle} px at width 192 on the covered subset. "
              "This comparison estimates the improvement available through the tested restoration architecture." + image_headroom, "",
              r"\begin{table}[ht]", r"\centering\small", r"\begin{tabular}{lrr}", r"\toprule",
              r"Contrast & Landmark gain & Endpoint gain \\",
              r" & (px at width 384) & (px at width 192) \\", r"\midrule"]
    for name, label, _ in CONTROLS:
        panel = near.get(name, {})
        lines.append(" & ".join((label, table_interval(panel.get("near_geometry_px")),
                                 table_interval(panel.get("endpoint_px_at_192")))) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Covered-scene onset results. Positive values favor the named command variant. Intervals are pointwise 95\% paired intervals.}",
              r"\end{table}", "", textwrap.fill(interpretation(0, summary), width=100)]

    lines += ["", r"\subsection{Sensitivity to the IMU stream}", "",
              "Table~" + r"\ref{tab:imu-stress}" + " reports the tracking effect of adding fresh joint targets in both scenes. "
              "Each comparison uses immediate processing and pairs both arms on the same eligible tracks. Run counts can differ by scene. "
              "These intervals describe individual contrasts. The simultaneous primary decision applies to the nominal sensor condition.", "",
              r"\begin{table}[ht]", r"\centering\small", r"\begin{tabular}{@{}p{0.4\linewidth}rr@{}}", r"\toprule",
              r"IMU condition & Covered scene & Obstacle scene \\",
              r" & (px at width 192) & (px at width 192) \\", r"\midrule"]
    for case, scenes in stress["cases"].items():
        estimates = [table_interval(stress_endpoint(scenes, scene), include_count=True) for scene in ("covered", "obstacles")]
        lines.append(" & ".join((CASES[case][0].replace("%", r"\%"), *estimates)) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}",
              r"\caption{Pointwise 95\% paired intervals for 12-frame endpoint gains from fresh joint targets at maneuver onset.}",
              r"\label{tab:imu-stress}", r"\end{table}"]
    (folder / "results.generated.tex").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("results", "transfer", "grandtour", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    args = parser.parse_args()
    summary = read(args.results / "study-summary.json")
    if not summary["evidence_verified"]:
        raise ValueError("Run the independent evidence audit before generating final results")
    frontier = read(args.results / "frontier-corrected.json")
    interventions = read(args.results / "intervention-summary.json")
    stress = read(args.results / "stress-summary.json")
    transfer = read(args.transfer / "latency.json")["cases"]
    args.output.mkdir(exist_ok=True)
    write_report(args.output / "report.txt", summary, frontier, interventions, stress, transfer, read(args.grandtour))
    write_manuscript(args.output, summary, frontier, interventions, stress)


if __name__ == "__main__":
    main()
