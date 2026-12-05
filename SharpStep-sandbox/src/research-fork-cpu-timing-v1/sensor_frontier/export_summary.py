"""Export a compact single-run timing table and replay the queue from per-frame inputs."""
from hashlib import sha256
import json
from math import floor, isclose
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ARMS = ("B", "S0_nominal", "S25_nominal", "C0_nominal", "D25_nominal",
        "S0_absent", "S25_absent", "C0_absent", "D25_absent")
NAMES = ("Команда корпуса, сразу", "Датчики с опорами, сразу", "Датчики с опорами, ожидание ≤25 мс",
         "Все сигналы, сразу", "Все сигналы, ожидание ≤25 мс", "IMU без опор, сразу",
         "IMU без опор, ожидание ≤25 мс", "IMU и команды без опор, сразу",
         "IMU и команды без опор, ожидание ≤25 мс")


def percentile95(sample):
    ordered = sorted(sample)
    idx = .95 * (len(ordered) - 1)
    left = floor(idx)
    right = min(left+1, len(ordered)-1)
    return ordered[left] + (idx-left)*(ordered[right]-ordered[left])


def require_close(a, b):
    if not isclose(a, b, rel_tol=1e-10, abs_tol=1e-6):
        raise ValueError(f"Timing mismatch {a} vs {b}")


def main():
    source = HERE/"result.json"
    raw = json.loads(source.read_text())
    cols = raw["columns_ms"]
    assert set(ARMS) == set(raw["summary"])
    data = []
    total_calls = 0
    threshold = 1000/30
    for arm in ARMS:
        percentiles = []
        within = 0
        count = 0
        for seed in raw["seeds"]:
            measures = {k:[] for k in ("compute", "packet", "queue", "ready", "center", "opening")}
            for branch in seed["branches"]:
                ready_ms = [1000*t for t in branch["ready_s"]]
                reference_ms = [1000*t for t in branch["reference_s"]]
                for ready, ref in zip(ready_ms,reference_ms,strict=True):
                    require_close(ready-ref, 15.)
                for repeats in branch["repeats"].values():
                    finish = ready_ms[2]
                    for i, ms in enumerate(repeats[arm], start=2):
                        ready, ref = ready_ms[i], reference_ms[i]
                        r = dict(zip(cols,ms,strict=True))
                        cpu = r["compute_total"]
                        require_close(cpu,r["motion_estimator"]+r["guidance_stack"]+r["network_rgb_output"])
                        wait = r["packet_wait"]
                        start=max(finish,ready+wait)
                        finish=start+cpu
                        queue=start-ready-wait
                        lat=finish-ready
                        require_close(queue,r["queue_wait"])
                        require_close(lat,r["ready_to_out"])
                        require_close(finish-(ref-15),r["first_row_open_to_out"])
                        for m,v in (("compute",cpu),("packet",wait),("queue",queue),("ready",lat),
                                    ("center",finish-ref),("opening",finish-ref+15)):
                            measures[m].append(v)
                        within+=lat<=threshold
                        count+=1
            percentiles.append({m:percentile95(s) for m,s in measures.items()})
        p95={m:mean(s[m] for s in percentiles) for m in percentiles[0]}
        saved=raw["summary"][arm]
        for calculated, recorded in (("compute","compute_total"),("packet","packet_wait"),("queue","queue_wait"),
                                     ("ready","ready_to_out"),("opening","first_row_open_to_out")):
            require_close(p95[calculated],saved["mean_within_seed_p95_ms"][recorded])
        require_close(p95["center"]-p95["ready"],15)
        require_close(p95["opening"]-p95["center"],15)
        assert count == raw["measured_frames_per_arm_including_repeat"] and count-within == saved["deadline_misses"]
        data.append({"arm":arm,"p95_ms":{k:round(v,6) for k,v in p95.items()},
                     "deadline_from_ready_ms":threshold,"within_deadline":within,
                     "measured_frames":count,"within_deadline_fraction":within/count})
        total_calls+=count
    compact={"source":"result.json","source_sha256":sha256(source.read_bytes()).hexdigest(),
             "trial_utc":[raw["started_utc"],raw["finished_utc"]],"completed_pairs":raw["completed_seed_count"],
             "assigned_pairs":raw["assigned_seed_count"],"distinct_rgb_times":raw["unique_rgb_times_scored"],
             "fps":30,"exposure_ms":20,"row_readout_ms":10,
             "time_relative_to_middle_row_center_ms":{"first_row_opens":-15,"last_row_opens":5,
                      "last_row_finishes_and_simulated_decoded_RGB_is_ready":15},
             "aggregation":"Equal mean of within-pair p95 across 8 seed pairs. 2 branches and 2 technical repeats per seed. CPU compute is measured; packets and FIFO are modeled.",
             "p95_ms_columns":{"compute":"measured motion estimator + dense geometry/stack + decoder and output",
                "packet":"modelled sensor wait", "queue":"modelled queue wait after packet eligibility",
                "ready":"RGB ready / end of last row exposure to output",
                "center":"middle row center to output","opening":"first row opens to output"},
             "timing_rows_verified":total_calls, "arms":data}
    (HERE/"summary.json").write_text(json.dumps(compact,indent=2,allow_nan=False)+"\n")
    def number(x):
        return f"{x:.2f}".replace(".",",")
    lines=["# Девять режимов на одном CPU", "",
           "Показаны восемь пригодных пар из девяти назначенных, 192 разных кадра и 384 измерения на режим с учётом двух технических повторов. Все числа ниже взяты из одного запуска на трёх физических ядрах i9-14900KF. Для p95 сначала вычислен квантиль внутри каждой пары, затем взято среднее по восьми парам.", "",
           "Нулевая отметка — середина экспозиции центральной строки. Первая строка открывается за 15 мс до неё. Последняя строка открывается через 5 мс после неё и заканчивает 20-миллисекундную экспозицию через 15 мс после нулевой отметки. В воспроизведении декодированный RGB доступен ровно в этот последний момент. На физической камере транспорт и декодирование измеряются отдельно.", "",
           "| Режим | p95 вычислений, мс | p95 от готовности RGB / конца экспозиции последней строки, мс | p95 от центра экспозиции, мс | p95 от открытия первой строки, мс | Уложилось за 33,33 мс от готовности RGB |",
           "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name,r in zip(NAMES,data,strict=True):
        m=r["p95_ms"]
        lines.append(f"| {r['arm']} · {name} | {number(m['compute'])} | {number(m['ready'])} | {number(m['center'])} | {number(m['opening'])} | {r['within_deadline']}/{r['measured_frames']} ({100*r['within_deadline_fraction']:.0f}%) |")
    lines+=["","Время вычислений измерено от запуска оценщика до материализации RGB uint8. Остальные три столбца p95 включают ожидание датчиков и очередь с периодом кадра 33,33 мс. Для порога использовано точное значение 1000/30. Очередь стартует пустой в каждом окне из 12 кадров. Точки отсчёта и отдельные квантили ожидания и очереди сохранены в summary.json.", "",
           "Пересборка таблицы и проверка исходных времён выполняются из humanoid_ws.", "",
           "```bash", "python3 projects/SharpStep-sandbox/runs/research-fork-cpu-timing-v1/sensor_frontier/export_summary.py",
           "sha256sum --check --quiet projects/SharpStep-sandbox/runs/research-fork-cpu-timing-v1/sensor_frontier/registration.sha256",
           "sha256sum --check --quiet projects/SharpStep-sandbox/runs/research-fork-cpu-timing-v1/attrition.sha256", "```", "",
           "Скрипт пересчитывает все 3 456 покадровых сумм и состояний очереди, оба сдвига опорной метки, девять p95 и долю прохождения дедлайна. В README.md приведена команда повторного измерения. Абсолютные задержки относятся к этой машине при нагрузке данного запуска."]
    (HERE/"timing-table.ru.md").write_text("\n".join(lines)+"\n")
    print(total_calls,"verified timing rows,",len(data),"arms")


if __name__=="__main__":
    main()
