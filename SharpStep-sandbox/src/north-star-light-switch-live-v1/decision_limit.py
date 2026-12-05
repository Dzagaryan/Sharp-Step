"""Read first red closure/receipt and safe actuator deadline for each measured STOP failure."""
from pathlib import Path
import argparse,json
P=Path(__file__).resolve().parent
def read(p):return json.loads(p.read_text())
def main(out):
    d=read(P/"design.json");s=read(P/"results.json");rows=[]
    for state,turn,arm,kind in d["order"]:
        z=s["routes"]["/".join((state,kind,arm))]
        if kind!="stop" or z["timely"]:continue
        spec=next(q for q in d["clips"] if q["clip_id"]==state)
        case=P/"cases"/"-".join((state,turn,arm,kind))
        frames=read(case/"vision/camera.json")["frames"];i=z["first_red"];deadline=z["last_safe"]/50
        if i is None:
            rows.append(dict(state=state,arm=arm,visible=False));continue
        last,first=frames[i-1:i+1]
        rows.append(dict(state=state,arm=arm,visible=True,signal_s=spec["signal_s"],deadline_tick=z["last_safe"],deadline_s=deadline,
          event_to_deadline_ms=1000*(deadline-spec["signal_s"]),first_red=i,previous_close_s=last["close_s"],first_open_s=first["open_s"],
          first_close_s=first["close_s"],detector=first["decision"],red_component_px=first["red_component_px"],associated_panel_px=first["associated_panel_px"],
          ack_s=first["ack_native_s"],close_late_ms=1000*(first["close_s"]-deadline),ack_late_ms=1000*(first["ack_native_s"]-deadline),
          measured_drift_cm=z["extra_cm"],omission_cm=z["omit_extra_cm"]))
    out.mkdir(parents=True,exist_ok=True)
    (out/"decision-limit.json").write_text(json.dumps(rows,indent=1)+"\n")
    text=["# Почему пропущен STOP на новом повороте 04","",
          "После завершения оптического и моторного скоринга эта дополнительная проверка читает без изменений кадры, дозы и моторный журнал всех неуспешных STOP основного прогона. Три пропуска пришлись на один правый поворот 04. Внешний сигнал изменил материал в 1,8625 с, а последнее безопасное применение по индивидуальной дозе +5 см приходилось на 1,880 с. Для реакции оставалось 17,5 мс.","",
          "| Затвор | Последнее закрытие до сигнала, с | Первый видимый красный | Закрытие, с | Позднее границы на, мс | Фактический привод, с | Красная компонента, px | Связанная область, px | Детектор |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for q in sorted(rows,key=lambda x:x["arm"]):
        text.append(f'| {q["arm"]} | {q["previous_close_s"]:.6f} | {q["first_red"]} | {q["first_close_s"]:.6f} | {q["close_late_ms"]:.3f} | {q["ack_s"]:.3f} | {q["red_component_px"]} | {q["associated_panel_px"]} | {q["detector"]} |')
    text+=["","При общей фазе камеры и поставке целого RGB даже завершение первой физически информативной экспозиции происходит позже срока. Мотор фактически получил её на следующем 50-Гц такте, на 20 мс позже дедлайна. Кроме того, текущий детектор потерял привязку области и выдал unknown. На всех трёх запусках движение до конца точно совпало с калибровкой полного пропуска, дополнительный путь составил 17,78 см.","","[Числа по первичным записям](decision-limit.json) · [Результаты серии](README.md)"]
    (out/"DECISION_LIMIT.md").write_text("\n".join(text)+"\n")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,default=P);main(p.parse_args().out)
