"""Audit repeated frame assignments and interpret the frozen gyro's eligibility."""
import csv
import json
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"four-stage-sensor-streams-v1"))
from gyro import PhysicalGyroPredictor, gyro_support, calibrated_threshold
from streams import Profile, wait_until, TOL
from replay import ARMS, CONFIGS, OPTICS


def report():
    result = json.loads((HERE/"results.json").read_text())
    with (HERE/"frames.csv").open() as src:
        events = list(csv.DictReader(src))
    assignments = {(r["route"],r["profile"],r["frame"],r["arm"],r["rep"]) for r in events}
    assert len(events) == len(assignments) == 10*24*len(CONFIGS)*len(ARMS)*2
    frames = {(r["route"],r["profile"],int(r["frame"]),r["arm"]):r for r in events if r["rep"]=="0"}
    for r in events:
        first = frames[r["route"],r["profile"],int(r["frame"]),r["arm"]]
        assert all(r[k]==first[k] for k in ["timeout","wait_ms","exposure"])
        assert r["pre_late"]=="False"
    support = {}
    for cfg in CONFIGS:
        tag = "-".join(map(str,cfg))
        counts = {a:{"PRE":0,"POST":0,"RGB_routes_equal_A":0} for a in ARMS[1:]}
        for route in range(51,61):
            rid = str(route)
            source = PhysicalGyroPredictor(route).source(Profile(*cfg))
            with np.load(OPTICS/"acquisitions"/f"{route}.npz") as data:
                ids, centers = data["frame_id"], data["time"]
            for arm, entry in counts.items():
                exp = np.array([int(frames[rid,tag,int(f),arm]["exposure"]) for f in ids])
                end = centers+(8+exp)/2000
                ready = wait_until(source,end)[0] if arm.startswith("V") else end
                for name, cut in [("PRE",centers-1/30),("POST",ready)]:
                    _, distance = gyro_support(source,cut,centers)
                    entry[name] += int((distance<=calibrated_threshold()+TOL).sum())
                arms = result["routes"][tag][rid]
                entry["RGB_routes_equal_A"] += int(arms["A"]["sha256"]==arms[arm]["sha256"])
        support[tag] = counts
    (HERE/"gyro-support.json").write_text(json.dumps(support,indent=2)+"\n")
    def fmt(v):
        return f'{v["mean"]:+.3f} [{v["lo"]:+.3f}, {v["hi"]:+.3f}]'
    lines = [
        "# При каких частотах новая сеть по командам выигрывает у сенсорной камеры",
        "",
        "На десяти ранее открытых маршрутах сравнили зафиксированную MLP с четырьмя контролями на шести профилях. Все 240 основных кадров учтены в каждом профиле, 220 ближних точек в шести маршрутах. Две повторные обработки 24 кадров в каждом маршруте целиком совпали по байтам. Во всех 14 400 измерениях подготовка параметров камеры завершилась до открытия экспозиции. Выдержка выбиралась алгоритмами, считывание составляло 8 мс. Часы CPU включают предсказание, геометрическую коррекцию, восстановление и материализацию конечного RGB. Время готовности RAW и ожидание каналов задаёт календарь воспроизведения входных пакетов.",
        "",
        "У прежней Б работает сенсорная регрессия с коррекцией угловой скорости по гироскопу. Дополнительно Б-shared получает ту же MLP, что и A, и меняет угловые компоненты при достаточной свежести гироскопа. Энкодеры и контакты участвуют в оценке движения у прежней Б, а у Б-shared корректирующее измерение даёт только IMU. Обе Б начинают сразу. У каждой есть версия В, ожидающая все три канала до 25 мс. Знаки в таблице выбраны так, что положительный выигрыш времени и положительное изменение PSNR выгодны A. Показаны средние парные маршрутные разности и 95%-е интервалы. Полные значения для каждого из четырёх соперников доступны в таблице данных.",
        "",
        "| IMU / энкодеры / контакты, Гц | A быстрее Б, мс | A быстрее В, мс | PSNR A−В, дБ | Свежий комплект В из 240 |",
        "|---|---:|---:|---:|---:|",
    ]
    full = []
    for cfg in CONFIGS:
        tag = "-".join(map(str,cfg))
        arms = result["pairs"][tag]
        b,v = arms["B_gyro"],arms["V_gyro"]
        lines.append(f'| {cfg[0]}/{cfg[1]}/{cfg[2]} | {fmt(b["effects"]["p95_ms"])} | {fmt(v["effects"]["p95_ms"])} | {fmt(v["effects"]["psnr"])} | {240-v["timeouts"]} |')
        for arm,x in arms.items():
            rec = dict(profile=tag,comparator=arm,pre_misses=x["pre_late"],post_timeouts=x["timeouts"],
                       joint=x["joint"],**x["passed"])
            for k,v in x["effects"].items():
                rec.update({k+"_"+s:z for s,z in v.items()})
            full.append(rec)
    with (HERE/"comparisons.csv").open("w") as out:
        w = csv.DictWriter(out,fieldnames=list(full[0]));w.writeheader();w.writerows(full)
    slow = support["10-20-10-20-1"]["B_shared"]
    imu = support["10-200-200-0-0"]["B_shared"]
    assert slow["POST"] == imu["POST"] == 0 and slow["RGB_routes_equal_A"] == imu["RGB_routes_equal_A"] == 10
    assert not any(r["joint"] for r in full)
    lines += [
        "",
        "В последней строке доставка задержана на 20 мс, фаза датчиков сдвинута на половину периода. Остальные профили имеют нулевую добавочную задержку и нулевую фазу. В пяти профилях нижняя граница выигрыша A относительно прежней В превышает 5 мс. Совместный порог времени и всех четырёх показателей качества не пройден ни в одном из 24 сравнений. Интервалы исследовательские, без поправки на перебор. В обоих режимах Б ни один профиль не дал нижней границы ≥5 мс.",
        "",
        "При 10/20/10 Гц и +20 мс у Б-shared и при изолированном замедлении IMU до 10 Гц прямой гироскоп прошёл допуск свежести 15 мс в 0/240 POST. У A и Б-shared все 240 RGB в каждом из этих профилей побитово совпали. Выигрыш A к такой Б при задержанном профиле составил всего 0,115 мс [0,095; 0,135]. При редком датчике контакта и быстром IMU ожидание сравнимо, однако A уступила ожидающей В с обычной сенсорной регрессией по полному PSNR на 0,221 дБ. Отсюда различие двух причин: любая редкая обязательная публикация увеличивает ожидание, а качество восстановления здесь особенно чувствительно к доступности гироскопа.",
        "",
        "Это открытый корпус с одними общими записанными движениями, независимая физика и моторная запись проверяются в отдельных опытах. [Протокол](DESIGN.md) · [Все 24 сравнения](comparisons.csv) · [Доступность гироскопа](gyro-support.json) · [Все назначения](frames.csv) · [Маршрутные значения и хеши RGB](results.json)",
    ]
    (HERE/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    report()
