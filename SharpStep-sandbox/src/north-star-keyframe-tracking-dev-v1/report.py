from pathlib import Path
import json
import numpy as np
root=Path(__file__).resolve().parent
s=json.loads((root/"results.json").read_text())
values={tag:[] for tag in ("pair","keyframe")}
for f in sorted((root/"timing").glob("*.json")):
    data=json.loads(f.read_text())
    for k in values:values[k].extend(data[k])
def n(value,dec=5):return f"{value:.{dec}f}".replace(".",",")
def ci(v):return f'{n(v["mean"])} [{n(v["ci95"][0])}; {n(v["ci95"][1])}]'
clock={k:dict(steps=len(v),median_ms=float(np.quantile(v,.5,method="inverted_cdf")),p95_ms=float(np.quantile(v,.95,method="inverted_cdf"))) for k,v in values.items()}
(root/"timings.json").write_text(json.dumps(clock,indent=2)+"\n")
text=["# Коррекция дрейфа трека на общем RGB","","На каждом шаге проверяли, можно ли уточнить положение ориентира по исходному кадру окна. Положение предложено последовательным потоком между соседними RGB. Прямое уточнение допускалось после двух проверок согласованности и ограничения сдвига в 2 нативных пикселя. Идентичные данные подавали обоим трекерам. Эталон служил для первичного назначения опор и оценки. Исходная реализация метрики побитно воспроизвела оценку каждой сборки во всех окнах с геометрической опорой. Для оценки проектной цели по качеству изображения остаётся исходный трекер.","",
"| Оптика | Исходный EPE, px192 | Уточнённый EPE, px192 | Снижение EPE [95% ДИ] | Δ удержания, п.п. |","|---|---:|---:|---:|---:|"]
for m in ("sharp","F2/raw","F8/raw","S/oldS","newS/newS","newJ/newJ"):
    x=s["contrasts"][f"{m} pair → {m} keyframe"]
    text.append(f'| {m} | {n(s["means"][m+" pair"]["epe"]["mean"])} | {n(s["means"][m+" keyframe"]["epe"]["mean"])} | {ci(x["epe"])} | {n(x["retention"]["mean"]*100,2)} |')
text.extend(["",f'У лучшей по исходной ошибке фиксированной GS8/raw выигрыш составил {ci(s["contrasts"]["F8/raw pair → F8/raw keyframe"]["epe"])} px. Порог +0,020 для этой конкретной поправки выше верхней границы. На более шумной GS2 оценка положительна, интервал включает проектный ориентир. Уровень значимости первично относится к GS8. С лучшим по уточнённой ошибке режимом F8/raw командный J/J получил {ci(s["contrasts"]["F8/raw keyframe → newJ/newJ keyframe"]["epe"])} px; внутри пары J/J к S/S — {ci(s["contrasts"]["newS/newS keyframe → newJ/newJ keyframe"]["epe"])} px.',"",
             f'Всего принято {s["accepted"]} из {s["attempts"]} попыток уточнения отдельных опор. Для шести способов получить изображение и 91 поддержанного окна исходный алгоритм имел p95 {n(clock["pair"]["p95_ms"],3)} мс, уточнённый {n(clock["keyframe"]["p95_ms"],3)} мс на одну пару кадров и весь текущий набор опор. Измерения включают прямой и обратный потоки, исключают геометрическую оценку и выдачу приводу. Повторы используют один поток OpenCV. Размер выборки для интервала выигрыша — 12 маршрутов, в том числе 1772 опоры в 91/96 окнах. Это диагностическая разработка на знакомых условиях. Подбор трекера и обучение новой сети по этим маршрутам не заменяют независимую проверку.',"",
             "[Регистрация](REGISTRATION.md) · [Численные результаты](results.json) · [Время каждого вызова](timing) · [Ошибка на идеально резкой последовательности](../north-star-continuous-stream-dev-v1/IMAGE_LIMIT_RESULTS.md)"])
(root/"README.md").write_text("\n".join(text)+"\n")
