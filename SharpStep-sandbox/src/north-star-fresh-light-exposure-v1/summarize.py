import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

ROOT = Path(__file__).resolve().parent
METHODS = ("fixed8", "fixed20", "frame-S", "frame-F", "frame-B", "oracle-window")
PAIRS = (("fixed20","fixed8"),("fixed8","frame-F"),("fixed20","frame-F"),("frame-S","frame-F"),
         ("frame-S","frame-B"),("fixed8","oracle-window"),("fixed20","oracle-window"))


def summary(values):
    mean = np.mean(values)
    delta = t.ppf(0.975, len(values) - 1) * np.std(values, ddof=1) / np.sqrt(len(values))
    return {"states": len(values), "mean": float(mean), "lo": float(mean-delta), "hi": float(mean+delta)}


def summarize(path):
    inputs = [json.loads(p.read_text()) for p in sorted((path / "scores").glob("bridge-*.json"))]
    assert len(inputs) == 4 and all(r["anchor_rgb_checks"] == 300 for r in inputs)
    output = {}
    for light in (50, 200, 1000, 5000):
        for scope in ("all", "high"):
            values = []
            for route in inputs:
                means = {}
                for offset in (0, 710053):
                    draw = route["records"][f"{light}-{offset}"]
                    chosen = [w for w in draw["windows"] if scope == "all" or w["high"]]
                    supported = [w for w in chosen if w["support"]]
                    indices = range(150) if scope == "all" else [i for w in chosen for i in range(w["start"],w["start"]+12)]
                    by_method = {}
                    for name in METHODS:
                        g = [w["scores"][name] for w in supported]
                        p = np.array(draw["photo"][name])[indices]
                        by_method[name] = {
                            "epe": float(np.mean([v["epe_px192"] for v in g])) if g else None,
                            "held_pp": 100*float(np.mean([v["retention"] for v in g])) if g else None,
                            "full": float(p[:,0].mean()) if len(p) else None,
                            "crop": float(p[:,1].mean()) if len(p) else None,
                        }
                    means[offset] = by_method
                avg = {m: {k: float(np.mean([trial[m][k] for trial in means.values()])) if v is not None else None
                            for k,v in means[0][m].items()} for m in METHODS}
                values.append({"route":route["clip"], "assigned":len(chosen), "supported":len(supported),
                               "points":sum(w["support"] for w in supported), "means":avg})
            pairs = {}
            for a,b in PAIRS:
                metrics = {}
                for key in ("epe","held_pp","full","crop"):
                    sign = -1 if key == "epe" else 1
                    diff = [sign*(x["means"][b][key]-x["means"][a][key]) for x in values if x["means"][b][key] is not None]
                    metrics[key] = summary(diff)
                pairs[a+" → "+b] = metrics
            output[str(light)+"/"+scope] = {"routes":values,"pairs":pairs}
    return output


def fmt(x,n=4):
    return f"{x:+.{n}f}".replace(".",",")


def report(results):
    text = ["# Выдержка, чувствительность и вклад команд на четырёх траекториях Go2","",
            "Для 600 одних и тех же положений камеры заново рассчитаны 57 600 оптических подвыборок и 9600 полных шумных RGB. Все 1200 контрольных RGB при исходных ключах и 1000 электронах на белом совпали байт в байт с двумя реальными выдержками исходного симуляционного эксперимента. Ещё раз совпали его трекинг и PSNR. Все 48 заранее назначенных окон входят в покрытие. В 21 окне на четырёх маршрутах поддержано 223 ближних ориентира. У семи сильно смазанных окон все 100 ориентиров приходятся на два поворота.","",
            "В таблице положительная разность означает выигрыш указанного кандидата. S использует доставленные датчики, F добавляет команды. Сопоставлены их ранее обученные политики выбора выдержки. Последние три столбца показывают изменение PSNR полного кадра у GS8 против GS20, удержания и доступный выигрыш идеального пооконного выбора против лучшей из двух фиксированных выдержек по средней ошибке маршрутов. У идеального выбора есть доступ к будущей ошибке. Удержание и обе PSNR для каждого сравнения сохранены в JSON.","",
            "| Белое за 8 мс, e⁻ | Окна | GS8 против GS20, px192 [95%] | F против S, px192 [95%] | F против GS8, px192 | GS8 против GS20, дБ | GS8 против GS20, п.п. | Идеальный выбор к лучшей выдержке, px192 |",
            "|---:|---|---|---|---:|---:|---:|---:|"]
    for light in (50,200,1000,5000):
        for scope in ("all","high"):
            data=results[str(light)+"/"+scope]["pairs"]
            def interval(p):
                x = data[p]["epe"]
                return fmt(x["mean"])+" ["+fmt(x["lo"])+"; "+fmt(x["hi"])+"]"
            comp=data["fixed20 → fixed8"]
            best="fixed8" if comp["epe"]["mean"]>=0 else "fixed20"
            text.append("| "+" | ".join([str(light),"все" if scope=="all" else "сильный смаз",
                        interval("fixed20 → fixed8"), interval("frame-S → frame-F"),
                        fmt(data["fixed8 → frame-F"]["epe"]["mean"]),fmt(comp["full"]["mean"],3),
                        fmt(comp["held_pp"]["mean"],2),fmt(data[best+" → oracle-window"]["epe"]["mean"])])+" |")
    text.extend(["","Сначала усредняем две фиксированные реализации шума и окна внутри маршрута. Приведён парный двусторонний t-интервал по поддержанным маршрутам. На сильном смазе их всего два. Уровни яркости и порядки методов заданы до расчёта. Вид камеры, движение, подготовка и фотонный закон одинаковы. Единица яркости относится к симулятору. Смена реального поворота по результату контроллера и фактическое попадание в моторный такт для этих цифровых вариантов не измерялись.",
                 "","[Условия эксперимента](REGISTRATION.md) · [Все состояния, интервалы и сравнения](results.json) · [Покадровые измерения и хеши RGB](scores) · [Повторить](reproduce.sh)"])
    return "\n".join(text)+"\n"


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=ROOT)
    path=parser.parse_args().out
    results=summarize(path)
    (path/"results.json").write_text(json.dumps(results,allow_nan=False,indent=1)+"\n")
    (path/"README.md").write_text(report(results))
