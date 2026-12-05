"""Describe the registered 144-dose physical responses before the camera contrast is examined."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
design=json.loads((ROOT/"design.json").read_text())
doses=design["calibration_doses_ms"]
lines=["# Калибровка 5 см по каждому маршруту","",
       "Go2 исполнял один и тот же поворот при физике 200 Гц и управлении 50 Гц. Для каждой ветви время сигнала "
       "фиксировано, торможение впервые передавалось на ближайшем допустимом такте после сигнала с добавкой от 0 до 200 мс "
       "или подавлялось на всём горизонте наблюдения. В таблице показано максимальное дополнительное продвижение по оси подхода "
       "в сантиметрах относительно реакции на ближайшем такте того же маршрута. Ноль в заголовке означает нулевую добавку. "
       "Абсолютный возраст той же реакции зависит от фазы события между моторными тактами.",
       "", "| Состояние | Направление | "+" | ".join(map(str,doses[:-1]))+" | Без тормоза | Возраст допустимого такта, мс | Возраст первой проверенной просрочки, мс |",
       "|"+ "|".join(["---"]*(len(doses)+4))+"|"]
fmt=lambda val,digits=2: "—" if val is None else f"{val:.{digits}f}".replace(".",",")
positive=0; later_recoveries=[]; unbounded=[]
for name,branch in design["assignments"]:
    records=[json.loads((ROOT/"scores-clock"/f"{name}-{branch}-{dose}.json").read_text()) for dose in doses]
    assert all(r["geometry"]["valid"] for r in records)
    costs=[100*(r["max_advance_m"]-records[0]["max_advance_m"]) for r in records]
    limit=design["tolerance_m"]*100
    fail=next((i for i,val in enumerate(costs[:-1]) if val>limit+1e-7),len(doses)-1)
    positive+=costs[-1]>limit+1e-7
    if any(val<=limit+1e-7 for val in costs[fail+1:-1]):
        later_recoveries.append(name.rsplit("-",1)[1])
    if fail==len(doses)-1:
        unbounded.append(name.rsplit("-",1)[1])
    last,first=records[fail-1],records[fail]
    cells=[name.rsplit("-",1)[1],branch,*[fmt(val) for val in costs],fmt(last["native_age_ms"]),fmt(first["native_age_ms"])]
    lines.append("| "+" | ".join(cells)+" |")
lines+=["",f"Положительный контроль с превышением +5 см при полном подавлении тормоза выполнен на {positive}/{len(design['assignments'])} состояниях. "
        "Дедлайн — последний из непрерывной последовательности безопасных испытанных тактов, начиная с нулевой добавки. "
        f"На состояниях {', '.join(later_recoveries)} встречались более поздние дозы с выкатом в пределах допуска после первого превышения. "
        f"На состояниях {', '.join(unbounded)} ни один испытанный конечный такт не превысил +5 см. "
        "Для них знаем допустимость всех доз до 200 мс и цену полного подавления, а точное время перехода за допуск не измерено.",
        "", "[Назначения, seeds и события](design.json) · [Результаты по каждой физической ветви](scores-clock)"]
(ROOT/"CALIBRATION.md").write_text("\n".join(lines)+"\n")
