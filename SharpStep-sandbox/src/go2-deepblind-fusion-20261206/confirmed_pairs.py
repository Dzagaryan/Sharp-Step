"""Release only complete, prespecified three-seed contrasts on independent strong-motion frames."""
import argparse
import csv
import time

import numpy as np
from selection import digest
from study_data import HERE, write_rows
from data import read


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def sources(stage):
    main = HERE if stage == 1 else HERE / f"round{stage}"
    root = main / ("confirmation" if stage == 1 else f"prospective-{stage}")
    return main / "freeze.json", root, HERE / "groups" / f"prospective-{stage}.csv"


def contrasts(lock):
    primary = lock["selected"]["full"]
    for arch in dict.fromkeys((primary, lock["selected"]["balanced"])):
        yield arch, "all_vs_best_rgb", (lock["baseline_rgb"], "rgb"), (arch, "full")
        for a,b,name in (("rgb","full","all_matched"), ("rgb","path","trajectory"),
                         ("path","path_commands","commands_after_trajectory"),
                         ("path_commands","full","sensors_after_commands"),
                         ("path_sensors","full","commands_after_sensors"),
                         ("full","full_command_path","command_path_retrained")):
            yield arch,name,(arch,a),(arch,b)


def measure(stage):
    freeze, root, roster = sources(stage)
    if not (freeze.is_file() and roster.is_file()):
        return False
    lock = read(freeze)
    seeds = lock["seeds"]
    group = rows(roster)
    keys = [(r["family"],r["route"],int(r["frame"])) for r in group]
    if len(set(keys)) != len(keys) or len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Invalid independent cohort or seed roster")
    strong = [k for k,r in zip(keys,group) if int(r["strong"])]
    families = sorted({k[0] for k in strong})
    by_family = [[k for k in strong if k[0] == f] for f in families]
    draws = np.random.default_rng(126206).integers(len(families), size=(20000,len(families)))
    canonical = set(keys)
    cache = {}
    def scores(model):
        if model in cache:
            return cache[model]
        a,t = model
        paths = [root/f"{a}-{t}-{seed}"/"native.csv" for seed in seeds]
        if not all(p.is_file() for p in paths):
            cache[model] = None
            return None
        values = []
        for path in paths:
            raw = rows(path)
            native = {(r["family"],r["route"],int(r["frame"])):float(r["mse"]) for r in raw}
            if len(raw) != len(keys) or native.keys() != canonical or not np.isfinite(list(native.values())).all():
                raise ValueError(f"Incomplete or invalid native scores {path}")
            values.append([np.mean([native[k] for k in frame_ids]) for frame_ids in by_family])
        cache[model] = np.mean(values,axis=0)
        return cache[model]
    approved = list(contrasts(lock))
    results = []
    for arch, name, reference, new in approved:
        original, changed = scores(reference), scores(new)
        if original is None or changed is None:
            continue
        dist = 100*(1-changed[draws].mean(1)/original[draws].mean(1))
        lo,hi = np.quantile(dist,[.025,.975])
        target = 30 if name=="all_vs_best_rgb" else 10 if name in ("trajectory","commands_after_trajectory","sensors_after_commands") else None
        gain = 100*(1-changed.mean()/original.mean())
        results.append(dict(arch=arch,comparison=name,base_arch=reference[0],base=reference[1],arm=new[1],
                            frames=len(strong),routes=len({k[1] for k in strong}),families=len(families),seeds=len(seeds),
                            mse_ref=original.mean(),mse_new=changed.mean(),gain=gain,low=lo,high=hi,
                            target=target,estimate_reaches_target=(gain>=target) if target else "",
                            lower_bound_above_target=(lo>target) if target else "",freeze_sha256=digest(freeze)))
    if not results:
        return False
    official = root/"gains.csv"
    if official.is_file():
        by = {(r["arch"],r["comparison"]):r for r in rows(official) if r["group"]=="strong" and r["condition"]=="native"}
        for r in results:
            other = by[r["arch"],r["comparison"]]
            for field in ("mse_ref","mse_new","gain","low","high"):
                np.testing.assert_allclose(r[field],float(other[field]),atol=2.e-8,rtol=0)
    output = root/"completed-pairs.csv"
    write_rows(output,results)
    print(f"Series {stage}: {len(results)} of {len(approved)} locked strong-motion pairs",flush=True)
    return True


def monitor(stage):
    from followup_jobs import publish
    freeze, root, roster = sources(stage)
    previous = None
    while True:
        snapshot = (freeze.is_file(), roster.is_file(), tuple(sorted(p.parent.name for p in root.glob("*/native.csv"))), all((root/(name+".csv")).is_file() for name in ("metrics","gains","groups","families")))
        if snapshot != previous:
            output = root/"completed-pairs.csv"
            before = digest(output) if output.is_file() else None
            if measure(stage) and (digest(output)!=before or snapshot[-1]):
                publish()
            previous = snapshot
        if snapshot[-1]:
            return
        time.sleep(45)


def report_sections(stage,sheet,tab,label,ci,num):
    freeze,root,roster=sources(stage)
    ready=root/"completed-pairs.csv"
    if not ready.is_file() or (root/"gains.csv").is_file():return False
    lock=read(freeze)
    names={"all_vs_best_rgb":"Все входы сверх сильнейшей картинки",
           "all_matched":"Все входы сверх картинки той же надстройки",
           "trajectory":"Траектория сверх картинки", "commands_after_trajectory":"Команды сверх картинки и траектории",
           "sensors_after_commands":"Датчики сверх картинки, траектории и команд",
           "commands_after_sensors":"Команды сверх картинки, траектории и датчиков",
           "command_path_retrained":"Команды дополнительно в предсказателе траектории"}
    records=rows(ready)
    from initialization_audit import run as audit_starts
    from study_data import save_json
    marker=root/"completed-initializations-source.json"
    source=digest(ready)
    starts=root/"completed-initialization-summary.csv"
    if not starts.is_file() or not marker.is_file() or read(marker)["pairs_sha256"]!=source:
        comparable=[dict(r,group="strong",condition="native",reference_condition="native",
                         reference_arch=r["base_arch"],reference_arm=r["base"]) for r in records]
        audit_starts(root,roster,comparable,prefix="completed-")
        save_json(marker,{"pairs_sha256":source})
    audits={(r["arch"],r["contrast"]):r for r in rows(starts)}
    for arch in dict.fromkeys(r["arch"] for r in records):
        part=[r for r in records if r["arch"]==arch]
        first=part[0]
        if first["freeze_sha256"]!=digest(freeze):raise ValueError("Frozen cohort selection changed")
        primary=arch==lock["selected"]["full"]
        role=("Самая низкая MSE полной системы на валидации" if primary else "Дополнительный финалист, выбранный по приростам от отдельных входов")
        intro=("<p>"+role+". Надстройка DeepBlind «"+label(arch)+"». Сильное движение, "+first["frames"]+
               " кадров, "+first["routes"]+" маршрутов, "+first["families"]+" независимых семейств. Каждая строка охватывает все кадры и "
               "все три старта у обеих моделей. Выход — целый восстановленный RGB. В основном варианте траектория предсказана по датчикам.</p>")
        table=[[names[r["comparison"]],num(float(r["mse_ref"]),3),num(float(r["mse_new"]),3),ci(r),
                audits[arch,r["comparison"]]["positive_seeds"]+" из 3"] for r in part]
        note=""
        if any(r["comparison"]=="command_path_retrained" for r in part):
            r=next(r for r in part if r["comparison"]=="command_path_retrained")
            note=("<p>В строке о предсказателе деблюрер в обоих случаях получает картинку + траекторию камеры + команды + датчики. "
                  "В первом случае траектория предсказана по датчикам, во втором — по датчикам и командам. "
                  "Деблюреры отдельно обучены со своим источником траектории. Дополнительный выигрыш равен "+ci(r)+".</p>")
        if any(r["comparison"]=="all_vs_best_rgb" for r in part):
            r=next(r for r in part if r["comparison"]=="all_vs_best_rgb")
            from baseline_accounting import account,explanation
            note+="<p>Лучшая RGB-модель по валидации — «"+label(lock["baseline_rgb"])+"».</p>"
            note+=explanation(account(root,roster,arch,lock,part),num)
        direct=audits.get((arch,"commands_after_sensors"))
        from signal_interaction import paragraph as interaction_paragraph
        interaction=interaction_paragraph(stage,arch,num)
        if interaction and stage<3:interaction=interaction.replace("<p>","<p>Дополнительный ретроспективный расчёт. ",1)
        note+=interaction
        if direct:
            per_seed=", ".join(num(float(direct["seed_"+str(i)]),3)+"%" for i in (1,2,3))
            note+=("<p>Когда деблюрер уже получает картинку, траекторию и датчики, добавление команд дало по трём обучениям "
                   +per_seed+". Основной ДИ учитывает семейства маршрутов при этих трёх обучениях. "
                   "При повторной выборке и семейств, и обучений интервал составляет ["
                   +num(float(direct["crossed_low"]),3)+"%; "+num(float(direct["crossed_high"]),3)+"%].</p>")
        sheet("Серия "+str(stage)+". Какие сравнения завершены у модели «"+label(arch)+"»?",intro+
              tab(["Как изменились входы","MSE до","MSE после","Снижение MSE [95% ДИ]","Стартов с выигрышем"],table)+note)
    return True


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("stage",type=int,choices=(1,2,3))
    p.add_argument("--watch",action="store_true")
    args=p.parse_args()
    (monitor if args.watch else measure)(args.stage)
