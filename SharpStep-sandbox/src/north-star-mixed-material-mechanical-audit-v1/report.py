import argparse
import json
from pathlib import Path
from statistics import mean

import numpy as np
H=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def cmp(a,b):
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        for k in a:cmp(a[k],b[k])
    elif isinstance(a,list):
        assert len(a)==len(b)
        for x,y in zip(a,b,strict=True):cmp(x,y)
    elif isinstance(a,float):assert abs(a-b)<1e-9,(a,b)
    else:assert a==b
def fmt(x,n=3):return "—" if x is None else f"{x:.{n}f}"
def build(c):
    r=read(H/(c+".json"));cmp(r,read(H/(c+"-repeat.json")))
    rows=r["pairs"];early=[p for p in rows if p["earlier"] in ("M","P")];color=[p for p in rows if p["color"]!="none"]
    lines=["# Успел ли повернуться корпус Go2", "",f"В симуляторе записано {r['cases']} поездок, {len(rows)} пар и {len(set(x['route'] for x in rows))} отдельных стартов. Из {len(color)} цветовых событий M раньше в {sum(x['earlier']=='M' for x in color)}, P раньше в {sum(x['earlier']=='P' for x in color)}, ничьих {sum(x['earlier']=='equal' for x in color)}, несопоставимых {sum(x['earlier']=='unpaired' for x in color)}. На контрольном оранжевом у обоих тихих ответов {sum(x['status']=={'M':'quiet','P':'quiet'} for x in rows if x['color']=='none')} из {len(rows)-len(color)} пар.","",
        "К моменту первого правильного действия второй сборки подписанная разность прироста yaw показывает механический ответ. Положительное число означает большее изменение корпуса первой сборки в требуемую сторону; изменение может включать уменьшение поворота в противоположную сторону. Знак координат мира — зелёный +yaw, красный −yaw. Последующие срезы дополнительно включают реакцию второй сборки и обратную связь.","",
        "| Кто раньше | Предыстория | Пар | Разные 12D до ответа | Поворот в пользу более ранней | Среднее подписанное, ° | Мин…макс, ° |","|---|---|---:|---:|---:|---:|---:|"]
    for leader in ["M","P"]:
        for title,flag in [("все",None),("одинаковая",True),("разная",False)]:
            group=[x for x in early if x["earlier"]==leader and (flag is None or flag==x["equal_physical_prefix"])]
            v=[x["signed_early_minus_late_at_later_action_deg"] for x in group]
            lines += [f"| {leader} | {title} | {len(v)} | {sum(x['first_targets12_in_interval'] is not None for x in group)} | {sum(k>0 for k in v)} | {fmt(mean(v) if v else None)} | {(fmt(min(v))+'…'+fmt(max(v))) if v else '—'} |"]
    lines += ["","Равная предыстория требует одинаковых физических поз вплоть до начального момента и всех реально выданных команд до него. Покрытие по всем парам — "+f"{sum(x['equal_physical_prefix'] for x in rows)}/{len(rows)}, по цветным — {sum(x['equal_physical_prefix'] for x in color)}/{len(color)}. У контролей без действия началом является фактическая запись материала. Дистанция ΔXY — норма разности перемещений двух оснований от их собственных начальных координат. Такт привода 20 мс, запись позы каждые 5 мс. В таблице Δyaw100/300 для цветов подписаны в требуемую сторону в порядке M−P, у sham оставлена мировая ось M−P.","",
        "| Старт | Цвет | Раньше | Общая физика | t₀, с | Δt, мс | Начало M−P, ° / мм XY | Поздний такт Δyaw ранней, ° / ΔXY мм | +100 мс Δyaw ° / XY абс. мм / ΔXY мм | +300 мс Δyaw ° / XY абс. мм / ΔXY мм |","|---|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for p in rows:
        s=p["snapshots"];a=s["start"];b=s.get("later_action")
        def trip(k):
            q=s[k];dg=q["signed_delta_M_minus_P_deg"] if p["color"]!="none" else q["delta_motion_M_minus_P_deg"]
            return f"{fmt(dg)} / {fmt(q['xy_separation_mm'])} / {fmt(q['xy_displacement_difference_mm'])}"
        lines += [f"| {p['route']} | {p['color']} | {p['earlier']} | {'да' if p['equal_physical_prefix'] else 'нет'} | {p['t0_s']:.3f} | {b['elapsed_ms'] if b else '—'} | {fmt(a['heading_gap_M_minus_P_deg'])} / {fmt(a['xy_separation_mm'])} | {fmt(p['signed_early_minus_late_at_later_action_deg'])} / {fmt(b['xy_displacement_difference_mm'] if b else None)} | {trip('plus100')} | {trip('plus300')} |"]
    lines += ["","В исходных данных поворот камеры совпадает с WXYZ корпуса. Из её позиции вычитаем повёрнутое крепление [0,15, 0, 0,15] м. Две независимые формулы (векторное произведение и SciPy Rotation), отдельные чтения физической шины, контроль реально применённых 12 углов и трёх высокоуровневых команд воспроизвели все результаты с максимальным допустимым отличием 10⁻⁹ в отчётных единицах. Разрешение исходной физики ограничено float32. Различия траекторий при разной предыстории описательны. Эти пары измеряют вращение корпуса и смещение основания при одной реакции; оценка вероятности падения и дедлайнов требует других данных.","",f"Покомпонентные реальные углы M/P, координаты XYZ, смещение в t₀, интервалы, времена и первые разные управляющие воздействия доступны в [{c}.json]({c}.json). [Предрегистрация](REGISTRATION.md).",""]
    (H/(c.upper()+".md")).write_text("\n".join(lines))
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("cohort",choices=["dev","confirm"]);build(p.parse_args().cohort)
