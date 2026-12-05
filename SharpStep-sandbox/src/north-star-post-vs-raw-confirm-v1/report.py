"""Independently rebuild the primary route contrasts and combine engineering gates."""
import csv
import json
import math
import statistics as stats
from pathlib import Path
from scipy.stats import t

HERE = Path(__file__).resolve().parent
load = lambda name: json.loads((HERE/name).read_text())


def number(x, precision=3):
    return f"{x:.{precision}f}".replace(".",",")


def estimate(vals, precision=3):
    return f"{number(vals['mean'],precision)} [{number(vals['lo'],precision)}; {number(vals['hi'],precision)}]"


def main():
    results = load("results.json")
    native = load("native-cases.json")
    shadow = load("shadow.json")
    routes = load("routes.json")
    specs = {v["clip_id"]:v for v in load("design.json")["clips"]}
    assert len(routes)==len(native)==len(specs)==12
    assert len(shadow)==12
    n_shadow = sum(r["verified"] for r in shadow.values())
    assert n_shadow==864
    visible = results["groups"]["visible"]
    primary = visible["contrasts"]["raw_to_post"]
    route_rows = []
    for r in routes:
        rid = r["route"]
        windows = [w["visible"] for w in r["windows"] if w["visible"]["n"]]
        post, raw = r["photo"]["post"], r["photo"]["raw"]
        row = dict(start=rid,surface=specs[rid]["surface"],windows=len(windows),points=sum(w["n"] for w in windows),
                   epe=stats.mean(w["raw"]["epe"]-w["post"]["epe"] for w in windows) if windows else None,
                   retention=stats.mean(w["post"]["retain"]-w["raw"]["retain"] for w in windows) if windows else None,
                   full=post["full"]-raw["full"],crop8=post["crop8"]-raw["crop8"],
                   engineering=native[rid]["engineering"],selected=native[rid]["selected"])
        route_rows.append(row)
    for k in ("epe","retention","full","crop8"):
        x = [row[k] for row in route_rows if row[k] is not None]
        mu = stats.mean(x)
        delta = t.ppf(.975,len(x)-1)*stats.stdev(x)/math.sqrt(len(x))
        for field,x_val in zip(("mean","lo","hi"),(mu,mu-delta,mu+delta),strict=True):
            assert abs(primary[k][field]-x_val)<1.e-10
    with (HERE/"routes.csv").open("w") as file:
        writer=csv.DictWriter(file,fieldnames=list(route_rows[0]))
        writer.writeheader()
        writer.writerows(route_rows)
    eng=sum(bool(r["engineering"]) for r in native.values())
    selected=sum(r["selected"] for r in native.values())
    timely=sum(r["timely_33"] for r in native.values())
    marker=sum(r["marker"] for r in native.values())
    absolute=[v["time"]["applied_ms"] for v in native.values()]
    support=visible["count"]
    n_frames=sum(r["frames"] for r in routes)
    passed=eng==12 and support["routes"]==12 and n_frames==720 and n_shadow==864 and all(results["passed"].values())
    decision=dict(complete=passed,numerical=results["passed"],engineering_starts=eng,supported_starts=support["routes"],
                  assigned_frames=n_frames,all_optical_frames=n_shadow,selected=selected,timely_33=timely)
    (HERE/"acceptance.json").write_text(json.dumps(decision,indent=2,ensure_ascii=False)+"\n")
    title="Все условия совместной приёмки выполнены." if passed else "Совместная приёмка остаётся открытой."
    lines=[
        "# Независимое подтверждение пользы постобработки на построчной камере Go2",
        "",
        f"**{title}** На двенадцати новых симуляционных стартах средний маршрутный выигрыш полного POST относительно собственного RAW по ошибке конца естественного 12-кадрового трека составил **{estimate(primary['epe'],4)} px192** (парный двухсторонний 95% ДИ). Требуемая нижняя граница +0,020 px192. В основной анализ вошли все {support['points']} исходные точки, геометрически видимые в течение окна, в {support['windows']}/60 окнах на {support['routes']}/12 стартах.",
        "",
        "Физика 200 Гц, камера 384×216 при 30 FPS, моторный контур 50 Гц. Одна замороженная многоканальная Б с калиброванной поправкой гироскопа обрабатывает доступные данные при получении RAW. Датчики 10/20/10 Гц, фаза полпериода, доставка +20 мс. До экспозиции камера выбирала 4/8/12/16 мс, считывание строк занимало 12 мс. Сравниваются необработанный зашумлённый кадр и полный POST на тех же входных байтах, при тождественных движении, экспозиции и шуме. Стенд Go2 исполнял обратную связь от POST, оба исхода скоринга используют его траекторию. Все семена и точный метод оценки зафиксированы до первого нового кадра. [Регистрация](DESIGN.md) · [Семена и порядок](design.json)",
        "",
        "| Первичная метрика | RAW | POST | Парный эффект [95% ДИ] | Нижняя граница допуска | Пройдено |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for key,label in (("epe","Ошибка трека, px192"),("retention","Удержание, % и разность п.п."),
                      ("full","Полный PSNR, дБ"),("crop8","PSNR crop8, дБ")):
        limits=results["registered_bounds"];means=visible["means"]
        lines.append(f"| {label} | {number(means['raw'][key]['mean'])} | {number(means['post'][key]['mean'])} | {estimate(primary[key],4)} | {number(limits[key],3)} | {'да' if results['passed'][key] else 'нет'} |")
    lines += ["","Положительный эффект означает уменьшение EPE или рост удержания/PSNR.",
              "","## Как влияет выбор точек","",
              "| Знаменатель | Точки | Окна | Снижение EPE [95% ДИ], px192 | Δ удержания [95% ДИ], п.п. |",
              "|---|---:|---:|---:|---:|"]
    for key,label in [("visible","Все непрерывно видимые (первичная)"),("eligible","Видимые и успешно сопровождаемые на sharp"),("initial","Все начальные с учётом геометрических потерь")]:
        view=results["groups"][key];c=view["count"];s=view["contrasts"]["raw_to_post"]
        lines.append(f"| {label} | {c['points']} | {c['windows']}/60 | {estimate(s['epe'],4)} | {estimate(s['retention'])} |")
    lines += ["","## Вторичное сопоставление составляющих","",
              "Условия и пороги основного сравнения закреплены до просмотра. Ниже вторичные описательные контрасты по всем геометрически видимым точкам, без поправки на множественность. Геометрия следует сохранённой оценке скорости на каждой строке, Photon означает тот же калиброванный фотонный фильтр, заключительный деблюр — один шаг обращения смаза.",
              "","| Переход | Снижение EPE [95% ДИ], px192 | Δ удержания [95% ДИ], п.п. | Δ PSNR full [95% ДИ], дБ |","|---|---:|---:|---:|"]
    stages=[("raw_to_raw_photon","RAW → Photon без геометрии"),("raw_to_warp","RAW → геометрия"),
            ("warp_to_warp_photon","Геометрия → геометрия + Photon"),
            ("warp_photon_to_post","Геометрия + Photon → полный POST"),("raw_photon_to_post","Один Photon на RAW → полный POST")]
    for key,label in stages:
        s=visible["contrasts"][key]
        lines.append(f"| {label} | {estimate(s['epe'],4)} | {estimate(s['retention'])} | {estimate(s['full'])} |")
    age_ok=sum(v["height_tilt_ok"] for v in native.values())
    reset_count=sum(bool(v["resets"]) for v in native.values())
    age="∞" if None in absolute else number(stats.mean(absolute),2)
    lines += ["","## Полнота исходов и воспроизводимость","",
              f"Инженерный темп прошли **{eng}/12**, дополнительный диагностический порог высоты и наклона — {age_ok}/12, число проездов со сбросом среды — {reset_count}. Для каждого из {n_frames} назначений есть RAW и итоговый RGB. Привод в симуляторе применил **{selected}/720** назначенных кадров, на {marker} обнаружена метка. В общей сложности {timely}/720 назначений уложились в 33,33 мс. Среднее маршрутных моторных p95 составляет {age} мс. Каждое окно использует одни и те же статические исходные углы, которые первый резкий кадр позволяет инициализировать. Потеря соответствия учитывается прежним штрафом, выбранный по GT начальный угол — условие этого протокола.",
              "",f"Побитовый пересчёт нативных этапов воспроизвёл {n_shadow}/864 изображений включая прогрев и хвост. Отдельный подсчёт первичных парных границ по оконным данным совпал с основным до 10⁻¹⁰. Результат проверки объединяет геометрическую коррекцию, подавление шума и деблюринг. Он не сравнивает способы доставки телеметрии, вклад команд или моторную реакцию отдельной RAW-ветки. [Маршрутные разности](routes.csv) · [Оконные результаты](routes.json) · [Машинная приёмка](acceptance.json) · [720 моторных квитанций](native-frame-receipts.csv) · [Проверки оптики](shadow.json)",
              "", "Для повтора оптического анализа из каталога опыта на файлах зарегистрированных проездов:",
              "", "```bash","sha256sum -c --quiet registration.sha256",
              "OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 taskset -c 23,24 /home/robotics/controlr-rsi-repro/venv/bin/python -B score.py",
              "/home/robotics/controlr-rsi-repro/venv/bin/python -B report.py","sha256sum -c --quiet artifacts.sha256","```"]
    (HERE/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
